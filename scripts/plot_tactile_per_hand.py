"""按左右灵巧手分别可视化触觉信号。

数据布局（臂优先）：tactile[0:20] 左手、tactile[20:40] 右手，
每只手 5 指 × 4 通道 = (fx, fy, fz, proximity)，即 reshape(2, 5, 4)。

每只手输出一张图，5 列（手指）× 2 行：
  上行：三轴力 fx / fy / fz —— 单位是原始计数 / 100
  下行：proximity —— 未缩放的原始计数，量级可达 1e6，必须与力分开画

另出一张左右对比图：每只手的合力随时间变化，用来看双手的分工与接力关系。
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "WenQuanYi Zen Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd

HANDS = ["左手", "右手"]
# 手指编号与解剖名称的对应，与 Pi0Config.dynamic_route_contact_fingers 的下标一致。
FINGERS = ["拇指", "食指", "中指", "无名指", "小指"]
CHANNELS = ["fx", "fy", "fz", "proximity"]
CHANNEL_LABELS = ["fx（切向力 x）", "fy（切向力 y）", "fz（法向力）", "proximity（接近度）"]
CHANNEL_COLORS = ["#C2410C", "#0E7490", "#4D7C0F", "#7C3AED"]


def plot_hand(tac: np.ndarray, hand: int, ep: int, out_path: pathlib.Path) -> None:
    """tac: [n, 2, 5, 4] 原始触觉。每个通道单独一个子图：4 行（通道）× 5 列（手指）。

    四个通道各自独立坐标轴 —— proximity 的量级可达 1e6，与三轴力共轴会把力压成直线。
    """
    n = len(tac)
    x = np.arange(n)
    fig, axes = plt.subplots(4, 5, figsize=(20, 11), sharex=True)

    for f in range(5):
        dead = np.allclose(tac[:, hand, f, :], 0)
        for c in range(4):
            ax = axes[c][f]
            ax.plot(x, tac[:, hand, f, c], lw=1.1, color=CHANNEL_COLORS[c])
            ax.axhline(0, color="#9CA3AF", lw=0.6, ls=":")
            ax.tick_params(labelsize=8)
            if c == 0:
                ax.set_title(FINGERS[f], fontsize=12, weight="bold")
            if f == 0:
                ax.set_ylabel(CHANNEL_LABELS[c], fontsize=9.5)
            if c == 3:
                ax.set_xlabel("帧", fontsize=9)
            # 传感器失效的手指直接标出来，避免被误读成「未接触」
            if dead:
                ax.text(0.5, 0.5, "全程为零（传感器失效）", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10, color="#B91C1C", weight="bold")

    fig.suptitle(f"episode {ep} — {HANDS[hand]}灵巧手触觉（5 指 × 4 通道，原始物理量）", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=115)
    plt.close(fig)


def plot_compare(tac: np.ndarray, ep: int, out_path: pathlib.Path) -> None:
    """左右手合力对比，看双手分工。"""
    n = len(tac)
    x = np.arange(n)
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)

    for hand in (0, 1):
        force = np.abs(tac[:, hand, :, :3]).sum(axis=(1, 2))
        axes[0].plot(x, force, lw=1.4, label=f"{HANDS[hand]}（5 指三轴力绝对值之和）")
        prox = tac[:, hand, :, 3].sum(axis=1)
        axes[1].plot(x, prox, lw=1.4, label=f"{HANDS[hand]} proximity 之和")
    axes[0].set_ylabel("接触力合计")
    axes[0].legend(fontsize=9, loc="upper left")
    axes[0].set_title(f"episode {ep} — 左右手对比", fontsize=13)
    axes[1].set_ylabel("proximity 合计")
    axes[1].set_xlabel("帧")
    axes[1].legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=115)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/ps/dataset/evt2/Pick")
    ap.add_argument("--episodes", type=int, nargs="*", default=[140, 33])
    ap.add_argument("--out-dir", default="eval_results_tactile_per_hand")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(pathlib.Path(args.data_root).glob("data/chunk-*/episode_*.parquet"))

    for ep_i in args.episodes:
        df = pd.read_parquet(files[ep_i], columns=["observation.tactile", "episode_index"])
        tac = np.stack(df["observation.tactile"].to_numpy()).astype(np.float64).reshape(-1, 2, 5, 4)
        ep = int(df["episode_index"].iloc[0])
        for hand in (0, 1):
            plot_hand(tac, hand, ep, out_dir / f"ep{ep:03d}_{'left' if hand == 0 else 'right'}.png")
        plot_compare(tac, ep, out_dir / f"ep{ep:03d}_compare.png")
        print(f"  episode {ep}（{len(tac)} 帧）完成")

    # 全数据集的逐指活跃度，用来判断哪些通道真正携带信息
    print("\n全数据集逐指统计（非零帧占比）:")
    act = np.zeros((2, 5, 4))
    total = 0
    for f in files:
        t = np.stack(pd.read_parquet(f, columns=["observation.tactile"])["observation.tactile"].to_numpy())
        t = t.reshape(-1, 2, 5, 4)
        act += (t != 0).sum(axis=0)
        total += len(t)
    print(f"{'':>6} " + " ".join(f"{FINGERS[i]:>24}" for i in range(5)))
    for hand in (0, 1):
        cells = [" ".join(f"{CHANNELS[c]}={act[hand, f, c] / total:>5.1%}" for c in range(3)) for f in range(5)]
        print(f"{HANDS[hand]:>6} " + " ".join(f"{c:>24}" for c in cells))
    print(f"\n{'':>6} " + " ".join(f"{FINGERS[i]:>12}" for i in range(5)) + "   ← proximity 非零占比")
    for hand in (0, 1):
        print(f"{HANDS[hand]:>6} " + " ".join(f"{act[hand, f, 3] / total:>12.1%}" for f in range(5)))
    print(f"\n（共 {total} 帧；三轴力全零表示该指传感器无输出）")
    print(f"已保存到 {out_dir.resolve()}")


if __name__ == "__main__":
    main()
