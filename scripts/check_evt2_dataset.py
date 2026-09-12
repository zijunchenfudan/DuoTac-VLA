"""体检 evt2/Pick 数据集，找出结构、数值、物理层面的异常。

分四组检查：
  A 结构   —— 文件与 meta 是否一致、帧索引是否连续、时间戳是否规则
  B 数值   —— NaN/Inf、恒定维度、饱和、重复帧（传感器卡死）
  C 物理   —— 关节跳变、rot6d 是否为合法旋转、触觉尖峰
  D 图像   —— 可解码、尺寸、纯黑/纯白（抽样）

只读不写。默认扫全量，图像抽样检查。
"""

import argparse
import io
import json
import pathlib
from collections import Counter

import numpy as np
import pandas as pd

FINGERS = ["拇指", "食指", "中指", "无名指", "小指"]
SEGMENTS = [("关节 [0:29]", slice(0, 29)), ("左手末端 [29:35]", slice(29, 35)),
            ("右手末端 [35:41]", slice(35, 41)), ("root rot6d [41:47]", slice(41, 47))]


def rot6d_orthonormality(d6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """rot6d 的两列应当是单位向量且互相正交。返回 (模长偏差, 正交性偏差)。"""
    a1, a2 = d6[:, 0:3], d6[:, 3:6]
    n1, n2 = np.linalg.norm(a1, axis=1), np.linalg.norm(a2, axis=1)
    dot = np.abs(np.sum(a1 * a2, axis=1)) / np.maximum(n1 * n2, 1e-9)
    return np.maximum(np.abs(n1 - 1), np.abs(n2 - 1)), dot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/ps/dataset/evt2/Pick")
    ap.add_argument("--image-sample", type=int, default=30, help="抽查多少条 episode 的图像")
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    files = sorted(root.glob("data/chunk-*/episode_*.parquet"))
    info = json.loads((root / "meta" / "info.json").read_text())
    eps_meta = {json.loads(l)["episode_index"]: json.loads(l)["length"]
                for l in (root / "meta" / "episodes.jsonl").read_text().splitlines() if l.strip()}
    fps = info["fps"]

    print(f"数据集: {root}")
    print(f"meta 声明: {info['total_episodes']} episodes / {info['total_frames']} frames / {fps} fps")
    print(f"实际 parquet 文件: {len(files)}\n")

    issues = []                        # (等级, 描述)
    tot_frames = 0
    len_mismatch, idx_gap, ts_bad, dup_runs = [], [], [], []
    nonfinite = Counter()
    ep_lengths = {}
    state_all_min = np.full(47, np.inf); state_all_max = np.full(47, -np.inf)
    tac_nonzero = np.zeros(40); tac_min = np.full(40, np.inf); tac_max = np.full(40, -np.inf)
    joint_jump_max = np.zeros(29); joint_jump_hits = []
    rot_norm_worst = 0.0; rot_orth_worst = 0.0
    neg_prox = 0; prox_total = 0

    for f in files:
        df = pd.read_parquet(f)
        ep = int(df["episode_index"].iloc[0])
        n = len(df)
        tot_frames += n
        ep_lengths[ep] = n

        # ---- A 结构 ----
        if eps_meta.get(ep) != n:
            len_mismatch.append((ep, eps_meta.get(ep), n))
        fi = df["frame_index"].to_numpy()
        if not np.array_equal(fi, np.arange(n)):
            idx_gap.append(ep)
        ts = df["timestamp"].to_numpy().astype(np.float64)
        dt = np.diff(ts)
        if len(dt) and (np.abs(dt - 1.0 / fps) > 1.0 / fps * 0.5).any():
            ts_bad.append((ep, float(dt.min()), float(dt.max())))

        S = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
        A = np.stack(df["action"].to_numpy()).astype(np.float64)
        T = np.stack(df["observation.tactile"].to_numpy()).astype(np.float64)

        # ---- B 数值 ----
        for name, X in (("state", S), ("action", A), ("tactile", T)):
            bad = (~np.isfinite(X)).sum()
            if bad:
                nonfinite[name] += int(bad)
        state_all_min = np.minimum(state_all_min, S.min(0)); state_all_max = np.maximum(state_all_max, S.max(0))
        tac_nonzero += (T != 0).sum(0)
        tac_min = np.minimum(tac_min, T.min(0)); tac_max = np.maximum(tac_max, T.max(0))
        # 连续重复帧：state 与上一帧完全相同，提示采集卡死
        same = np.all(np.diff(S, axis=0) == 0, axis=1)
        if same.any():
            run = 0; best = 0
            for v in same:
                run = run + 1 if v else 0
                best = max(best, run)
            if best >= 5:
                dup_runs.append((ep, int(best)))

        # ---- C 物理 ----
        jj = np.abs(np.diff(S[:, :29], axis=0))
        if len(jj):
            joint_jump_max = np.maximum(joint_jump_max, jj.max(0))
            # 单帧跳变超过 0.5 rad（30fps 下 = 15 rad/s）视为不合理
            hit = np.argwhere(jj > 0.5)
            for r, c in hit[:3]:
                joint_jump_hits.append((ep, int(r), int(c), float(jj[r, c])))
        nrm, orth = rot6d_orthonormality(S[:, 41:47])
        rot_norm_worst = max(rot_norm_worst, float(nrm.max()))
        rot_orth_worst = max(rot_orth_worst, float(orth.max()))
        prox = T.reshape(-1, 2, 5, 4)[:, :, :, 3]
        neg_prox += int((prox < 0).sum()); prox_total += prox.size

    # ================= 报告 =================
    print("=" * 74)
    print("A · 结构完整性")
    print("=" * 74)
    print(f"  总帧数: 实际 {tot_frames} / meta 声明 {info['total_frames']} "
          f"-> {'一致' if tot_frames == info['total_frames'] else '不一致 ⚠'}")
    print(f"  episode 长度与 meta 不符: {len(len_mismatch)} 条" + (f"  {len_mismatch[:5]}" if len_mismatch else ""))
    print(f"  frame_index 不连续: {len(idx_gap)} 条" + (f"  {idx_gap[:5]}" if idx_gap else ""))
    print(f"  时间戳间隔异常（偏离 1/fps 超 50%）: {len(ts_bad)} 条" + (f"  {ts_bad[:3]}" if ts_bad else ""))
    L = np.array([ep_lengths[k] for k in sorted(ep_lengths)])
    print(f"  episode 长度: min={L.min()} p5={int(np.percentile(L,5))} 中位={int(np.median(L))} "
          f"p95={int(np.percentile(L,95))} max={L.max()}")
    short = [k for k in sorted(ep_lengths) if ep_lengths[k] < np.percentile(L, 5)]
    print(f"  偏短的 episode（<p5）: {short[:10]}")

    print()
    print("=" * 74)
    print("B · 数值异常")
    print("=" * 74)
    print(f"  NaN/Inf: {dict(nonfinite) if nonfinite else '无'}")
    const_state = [i for i in range(47) if state_all_max[i] - state_all_min[i] < 1e-9]
    print(f"  state 恒定维度: {const_state if const_state else '无'}")
    dead_tac = [i for i in range(40) if tac_nonzero[i] == 0]
    if dead_tac:
        for d in dead_tac:
            h, r = divmod(d, 20); fg, c = divmod(r, 4)
            print(f"  触觉 dim {d:>2} 全程为零 ⚠  = {'左' if h==0 else '右'}手 {FINGERS[fg]} "
                  f"{['fx','fy','fz','proximity'][c]}")
    else:
        print("  触觉恒零维度: 无")
    print(f"  连续重复帧 ≥5 的 episode: {len(dup_runs)} 条" + (f"  最长 {max(d[1] for d in dup_runs)} 帧 {dup_runs[:5]}" if dup_runs else ""))
    print(f"  proximity 出现负值: {neg_prox} / {prox_total} ({neg_prox/max(prox_total,1):.3%})")

    print()
    print("=" * 74)
    print("C · 物理合理性")
    print("=" * 74)
    print(f"  关节单帧最大跳变: {joint_jump_max.max():.4f} rad (维度 {int(joint_jump_max.argmax())})"
          f"  = {joint_jump_max.max()*30:.1f} rad/s")
    print(f"  单帧跳变 >0.5 rad 的次数: {len(joint_jump_hits)}" +
          (f"  例: {joint_jump_hits[:3]}" if joint_jump_hits else "  （无）"))
    print(f"  rot6d 列模长偏离 1 的最大值: {rot_norm_worst:.4f} "
          f"-> {'正常' if rot_norm_worst < 0.05 else '异常 ⚠'}")
    print(f"  rot6d 两列正交性偏差最大值: {rot_orth_worst:.4f} "
          f"-> {'正常' if rot_orth_worst < 0.05 else '异常 ⚠'}")
    print(f"  触觉取值范围: 力通道 [{min(tac_min[[i for i in range(40) if i%4<3]]):.1f}, "
          f"{max(tac_max[[i for i in range(40) if i%4<3]]):.1f}]  "
          f"proximity [{min(tac_min[3::4]):.0f}, {max(tac_max[3::4]):.0f}]")

    print()
    print("=" * 74)
    print("D · 图像（抽样）")
    print("=" * 74)
    from PIL import Image
    rng = np.random.default_rng(0)
    pick = rng.choice(len(files), size=min(args.image_sample, len(files)), replace=False)
    bad_img = []; sizes = Counter(); dark = 0; checked = 0
    for i in pick:
        df = pd.read_parquet(files[i], columns=["observation.images.camera_top"])
        col = df["observation.images.camera_top"].to_numpy()
        for j in [0, len(col) // 2, len(col) - 1]:
            try:
                im = np.asarray(Image.open(io.BytesIO(col[j]["bytes"])).convert("RGB"))
                sizes[im.shape] += 1
                if im.mean() < 5 or im.mean() > 250:
                    dark += 1
                checked += 1
            except Exception as e:                       # noqa: BLE001
                bad_img.append((int(i), j, str(e)[:50]))
    print(f"  抽查 {checked} 张图（{len(pick)} 条 episode × 首/中/尾）")
    print(f"  解码失败: {len(bad_img)}" + (f"  {bad_img[:3]}" if bad_img else ""))
    print(f"  尺寸分布: {dict(sizes)}")
    print(f"  纯黑/纯白（均值<5 或 >250）: {dark}")


if __name__ == "__main__":
    main()
