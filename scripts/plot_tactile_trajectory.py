"""沿任务轨迹可视化触觉信号，检查它是否与任务阶段对齐。

数据集没有成功/失败标签（221 条全是演示），所以无法直接验证「触觉与任务成败的关系」。
本脚本回答可验证的那部分：触觉是否携带任务相关的时序结构 —— 接触的起止是否与
抓取阶段（末端执行器闭合）和搬运阶段对齐，还是与任务无关的噪声。

每条 episode 画三层：
  1. 双手接触力幅值（五指三轴力之和，排除 proximity）
  2. 末端执行器闭合信号（每手 6 维均值，归一化空间）
  3. 触觉 40 维热力图 —— 看清是哪些手指/通道在响应
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd

import openpi.training.config as _config

FINGER_LABELS = [f"{h}{f}{c}" for h in "LR" for f in range(5) for c in ("x", "y", "z", "p")]
# EVT2 每手末端执行器 6 维，只用于画闭合曲线，不参与模型。
CLOSURE_DIMS = (tuple(range(29, 35)), tuple(range(35, 41)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="wbc_pick")
    ap.add_argument("--data-root", default="/home/ps/dataset/evt2/Pick")
    ap.add_argument("--episodes", type=int, nargs="*", default=[140, 187, 33, 5])
    ap.add_argument("--out-dir", default="eval_results_tactile")
    args = ap.parse_args()

    tc = _config.get_config(args.config)
    ns = json.loads((tc.assets_dirs / tc.data.repo_id / "norm_stats.json").read_text())["norm_stats"]
    sq01, sq99 = np.array(ns["state"]["q01"]), np.array(ns["state"]["q99"])
    tq01, tq99 = np.array(ns["tactile"]["q01"]), np.array(ns["tactile"]["q99"])
    qn = lambda x, a, b: (x - a) / (b - a + 1e-6) * 2 - 1  # noqa: E731

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(pathlib.Path(args.data_root).glob("data/chunk-*/episode_*.parquet"))

    stats = []
    for ep_i in args.episodes:
        df = pd.read_parquet(files[ep_i])
        state = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
        tac = np.stack(df["observation.tactile"].to_numpy()).astype(np.float32)
        ep = int(df["episode_index"].iloc[0])
        n = len(state)
        raw = tac.reshape(-1, 2, 5, 4)
        norm = qn(tac, tq01, tq99).reshape(-1, 2, 5, 4)

        fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 2, 3]})

        # 1) 双手接触力幅值（原始物理量，与归一化无关）
        force = {}
        for arm in range(2):
            force[arm] = np.abs(raw[:, arm, :, :3]).sum(axis=(1, 2))
            axes[0].plot(force[arm], label=f"{'左' if arm == 0 else '右'}手三轴力之和", lw=1.3)
        axes[0].set_ylabel("接触力幅值")
        axes[0].legend(fontsize=8, loc="upper left")
        axes[0].set_title(f"episode {ep}（{n} 帧）— 触觉信号与任务阶段的对齐", fontsize=12)

        # 2) 末端执行器闭合信号（任务阶段的运动学指示）
        sn = qn(state, sq01, sq99)
        for arm, dims in enumerate(CLOSURE_DIMS):
            cl = sn[:, list(dims)].mean(1)
            axes[1].plot(cl, lw=1.3, label=f"{'左' if arm == 0 else '右'}手闭合信号")
        axes[1].set_ylabel("闭合信号（归一化）")
        axes[1].legend(fontsize=8, loc="upper left")

        # 3) 40 维触觉热力图（归一化后），行按 手-指-通道 排列
        im = axes[2].imshow(norm.reshape(n, 40).T, aspect="auto", origin="lower",
                            cmap="magma", vmin=-1, vmax=1, interpolation="nearest")
        axes[2].set_yticks(range(0, 40, 4), [FINGER_LABELS[i] for i in range(0, 40, 4)], fontsize=7)
        axes[2].set_ylabel("触觉维度（手-指-通道）")
        axes[2].set_xlabel("帧")
        fig.colorbar(im, ax=axes[2], pad=0.01, fraction=0.03, label="归一化值")

        fig.tight_layout()
        fig.savefig(out_dir / f"tactile_ep{ep:03d}.png", dpi=115)
        plt.close(fig)

        # 量化：接触起始与末端执行器开始闭合的时间差
        row = {"episode": ep, "frames": n}
        for arm, dims in enumerate(CLOSURE_DIMS):
            cl = sn[:, list(dims)].mean(1)
            closing = np.flatnonzero(cl > 0.0)
            contact = np.flatnonzero(force[arm] > 1.0)
            row[f"arm{arm}_闭合起始"] = int(closing[0]) if len(closing) else -1
            row[f"arm{arm}_接触起始"] = int(contact[0]) if len(contact) else -1
            row[f"arm{arm}_接触占比"] = float((force[arm] > 1.0).mean())
        stats.append(row)
        print(f"  episode {ep:>3} 完成")

    print(f"\n{'ep':>5} {'帧数':>6} " + " ".join(f"{k:>12}" for k in stats[0] if k not in ("episode", "frames")))
    for r in stats:
        vals = " ".join(
            f"{r[k]:>12.1%}" if "占比" in k else f"{r[k]:>12d}"
            for k in r if k not in ("episode", "frames")
        )
        print(f"{r['episode']:>5} {r['frames']:>6} {vals}")
    print(f"\n已保存到 {out_dir.resolve()}")


if __name__ == "__main__":
    main()
