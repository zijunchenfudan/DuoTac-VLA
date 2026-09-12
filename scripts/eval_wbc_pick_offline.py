"""离线评估 wbc_pick：在数据集上逐帧推理，画出预测与真值的拟合曲线并保存指标。

与 eval_step_by_step.py 不同，这里不经过 websocket 服务，直接用
policy_config.create_trained_policy 在本进程加载 checkpoint 推理。

两个关键处理：
  1. 观测里带上 episode_index，让 Evt2HeadingCanonicalize 真正生效 ——
     否则推理路径不做朝向规范化，而模型是在规范化后的数据上训练的，root 姿态会整体偏掉
     （实测 root rot6d MAE 会从 0.015 恶化到 0.325）。
  2. 真值动作的 root 姿态 [41:47] 也用同一条 episode 的 action 初始 yaw 做规范化，
     这样预测与真值处在同一坐标系下才可比。前 41 维不受影响。

评估方式与 eval_step_by_step.py 一致：逐帧闭环 —— 遍历每一帧重新推理，
只取 action_chunk[0] 作为该帧动作，与该帧真值比较。不做「一次预测 50 步」的开环评估。

输出（默认 eval_results/<config>_<step>/）：
  trajectory_ep<N>_<段名>.png   —— 沿整条 episode 的真值 vs 逐帧预测
  metrics.json                  —— 分段汇总指标
  per_dim.csv                   —— 逐维 MAE，便于定位学得差的维度

注意：训练用了全部 221 个 episode（info.json 的 splits 只有 train），
所以本脚本衡量的是拟合程度，不是泛化能力。
"""

import argparse
import csv
import io
import json
import pathlib
from collections import deque

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 图里有中文标题，指定 CJK 字体避免显示成方块。
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd
from PIL import Image

import openpi.policies.evt2_root_rot as evt2_root_rot
import openpi.policies.policy_config as _policy_config
import openpi.training.config as _config

# 47 维动作的分段，与 convert_evt2_data_to_lerobot.py 的布局一致。
SEGMENTS = [
    ("joints", "关节 [0:29]", slice(0, 29)),
    ("ee_left", "左手末端 [29:35]", slice(29, 35)),
    ("ee_right", "右手末端 [35:41]", slice(35, 41)),
    ("root_rot6d", "root rot6d [41:47]", slice(41, 47)),
]


def decode_image(cell) -> np.ndarray:
    """LeRobot 的 image dtype 在 parquet 里是 {'bytes':..., 'path':...} 的 PNG。"""
    return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))


def plot_trajectory(gt, pred, frames, seg_name, seg_slice, ep, out_path):
    """沿时间轴画真值与逐帧闭环预测。"""
    dims = list(range(seg_slice.start, seg_slice.stop))
    ncol = 4
    nrow = int(np.ceil(len(dims) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.3 * nrow), squeeze=False)
    for i, d in enumerate(dims):
        ax = axes[i // ncol][i % ncol]
        ax.plot(np.arange(len(gt)), gt[:, d], color="#1f77b4", lw=1.4, label="真值")
        ax.plot(frames, pred[:, d], color="#d62728", lw=1.2, ls="--", marker=".", ms=3, label="预测")
        ax.set_title(f"dim {d}", fontsize=9)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)
    for j in range(len(dims), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle(f"episode {ep} — {seg_name}（逐帧闭环预测）", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="wbc_pick")
    ap.add_argument("--checkpoint", default="checkpoints/wbc_pick/wbc_pick/19999")
    ap.add_argument("--data-root", default="/home/ps/dataset/evt2/Pick")
    ap.add_argument("--episodes", type=int, default=3, help="评估多少条 episode")
    ap.add_argument("--stride", type=int, default=5, help="每隔多少帧推理一次")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="eval_results")
    args = ap.parse_args()

    train_config = _config.get_config(args.config)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    history_len = max(data_config.dynamic_history_len, 1)
    horizon = train_config.model.action_horizon

    out_dir = pathlib.Path(args.out_dir) / f"{args.config}_{pathlib.Path(args.checkpoint).name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"结果输出目录: {out_dir.resolve()}")

    print(f"加载 checkpoint: {args.checkpoint}")
    policy = _policy_config.create_trained_policy(train_config, args.checkpoint)

    # 朝向规范化用的初始 yaw 表（真值动作用 action 侧的 yaw）。
    _, init_yaw_action = evt2_root_rot.load_heading_init_yaw(
        train_config.assets_dirs / train_config.data.repo_id / "heading_init_yaw.json"
    )

    files = sorted(pathlib.Path(args.data_root).glob("data/chunk-*/episode_*.parquet"))
    rng = np.random.default_rng(args.seed)
    picked = sorted(rng.choice(len(files), size=min(args.episodes, len(files)), replace=False))
    print(f"评估 episode: {picked}（每 {args.stride} 帧推理一次，action_horizon={horizon}）\n")

    per_dim_err = np.zeros(47)
    per_dim_base = np.zeros(47)
    counts = 0

    for ep_i in picked:
        df = pd.read_parquet(files[ep_i])
        state = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
        action = np.stack(df["action"].to_numpy()).astype(np.float32)
        tactile = np.stack(df["observation.tactile"].to_numpy()).astype(np.float32)
        imgs = df["observation.images.camera_top"].to_numpy()
        ep = int(df["episode_index"].iloc[0])
        yaw_a = float(init_yaw_action[ep])

        # 真值统一转到与预测相同的规范化坐标系（只影响 root 姿态那 6 维）。
        gt_all = action.copy()
        gt_all[:, 41:47] = evt2_root_rot.remove_yaw_rot6d(action[:, 41:47], yaw_a)

        frames, first_steps = [], []
        # 闭环逐帧评估：遍历每一帧，只取 action_chunk[0] 作为该帧的动作，与该帧真值比较。
        # 这里不能按 len(state) - horizon 截断 —— 逐帧只需要 gt[t] 一个动作，
        # 截断会丢掉每条 episode 末尾 horizon 帧，而那正是任务收尾大幅动作所在的区间。
        for t in range(0, len(state), args.stride):
            buf = deque(maxlen=history_len)
            for k in range(max(0, t - history_len + 1), t + 1):
                buf.append(tactile[k])
            while len(buf) < history_len:      # episode 开头用首帧填充，与 LeRobot padding 一致
                buf.appendleft(tactile[max(0, t - history_len + 1)])

            pred = np.asarray(
                policy.infer(
                    {
                        "images": {"camera_top": decode_image(imgs[t])},
                        "state": state[t],
                        "tactile": np.stack(buf),
                        "episode_index": np.asarray([ep]),   # 让朝向规范化生效
                        "prompt": train_config.data.default_prompt,
                    }
                )["actions"]
            )
            # 逐帧闭环：只比较 chunk 的第 0 步与当前帧真值，不掺入长时程误差。
            gt_now = gt_all[t]
            naive_now = state[t].copy()
            naive_now[41:47] = evt2_root_rot.remove_yaw_rot6d(state[t][41:47], yaw_a)

            per_dim_err += np.abs(pred[0] - gt_now)
            per_dim_base += np.abs(naive_now - gt_now)
            counts += 1

            frames.append(t)
            first_steps.append(pred[0])

        first_steps = np.stack(first_steps)
        for key, label, sl in SEGMENTS:
            plot_trajectory(
                gt_all, first_steps, frames, label, sl, ep, out_dir / f"trajectory_ep{ep:03d}_{key}.png"
            )
        print(f"  episode {ep:>3}（{len(state)} 帧，{len(frames)} 次推理）完成")

    per_dim_err /= counts
    per_dim_base /= counts

    # 各段量纲不同（关节是弧度、末端执行器是 0-1000 计数），用该段 q01-q99 跨度归一后才可比。
    ns = json.loads(
        (pathlib.Path(args.checkpoint) / "assets" / train_config.data.repo_id / "norm_stats.json").read_text()
    )["norm_stats"]["actions"]
    span = np.array(ns["q99"]) - np.array(ns["q01"])

    summary = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "episodes": [int(x) for x in picked],
        "num_inferences": counts,
        "note": "训练集内评估：数据集 splits 只有 train，模型见过全部 221 个 episode",
        "segments": {},
    }
    print(f"\n共 {counts} 次推理\n")
    print(f"{'动作分段':>20} {'模型 MAE':>12} {'朴素基线 MAE':>14} {'相对基线':>10} {'MAE/数据跨度':>13}")
    for key, label, sl in SEGMENTS:
        m, b = per_dim_err[sl].mean(), per_dim_base[sl].mean()
        rel = m / span[sl].mean()
        summary["segments"][key] = {
            "mae": float(m), "naive_mae": float(b), "vs_naive": float(m / b), "mae_over_span": float(rel),
        }
        print(f"{label:>20} {m:>12.4f} {b:>14.4f} {m / b:>9.1%} {rel:>12.1%}")

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "per_dim.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dim", "segment", "mae", "naive_mae", "vs_naive", "mae_over_span"])
        for d in range(47):
            seg = next(label for _, label, sl in SEGMENTS if sl.start <= d < sl.stop)
            w.writerow([d, seg, f"{per_dim_err[d]:.6f}", f"{per_dim_base[d]:.6f}",
                        f"{per_dim_err[d] / per_dim_base[d]:.4f}", f"{per_dim_err[d] / span[d]:.4f}"])

    print(f"\n已保存到 {out_dir.resolve()}:")
    for p in sorted(out_dir.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
