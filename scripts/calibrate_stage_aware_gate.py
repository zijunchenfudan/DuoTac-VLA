"""Calibrate DuoTac-VLA's stage-aware dual-route gating mechanism.

The statistics use the same q01-q99 quantile-normalized space as training
(``transforms.Normalize._normalize_quantile``):
    x_norm = (x - q01) / (q99 - q01 + 1e-6) * 2 - 1

The three parameters match their Pi0Config field descriptions:
    static_route_activation_threshold -- valley between modes in the normalized gripper histogram;
    dynamic_route_contact_baseline -- per-dimension tactile median over OPEN-stage frames
        (the full 20-dimensional no-contact rest value). q01-q99 normalization maps dimensions
        resting near q01 to -1, but rest values differ by dimension and raw proximity rest is not
        zero, so the baseline must be measured rather than derived from q01/q99;
    dynamic_route_activation_threshold -- CONTACT-stage threshold for RMS deviation from the baseline over
        the primary three fingers (thumb/index/middle, indices 0, 1, 2). Automatic valley detection
        can fail on narrow noise clusters, so the script prints OPEN/non-OPEN distributions, candidate
        classification rates, and gate switches per episode. Select a threshold manually from the
        gap between the OPEN noise range (p95-p99) and the main CONTACT distribution.

Usage: update the norm_stats and dataset paths in DATASETS, then run the script.
Write results to the _XXX_STAGE_AWARE_GATE constants in training/config.py and rerun after
recomputing normalization statistics.

双臂：把 NUM_ARMS 设为 2、STAGE_STATE_GROUPS 填每臂的闭合信号维度即可。脚本会逐臂独立标定
（每条臂只用自己的夹爪维度和自己那 20 维触觉切片），并按臂优先顺序输出 40 维 baseline。
两条臂的阈值必须各自标定：传感器批次、装配和归一化区间都不同，单臂结果也不能挪用到双臂任务上。
"""

import glob
import json
import os

import numpy as np
import pandas as pd

DATA_ROOT = os.environ.get("DUOTAC_DATA_ROOT", "/path/to/tactile_datasets")
ASSETS_ROOT = os.environ.get("DUOTAC_ASSETS_ROOT", "/path/to/tactile_assets")
# Dataset -> (norm_stats.json path, candidate threshold list)
DATASETS = {
    "Shake_3_Bottles": (
        os.path.join(ASSETS_ROOT, "shake_3_bottles", "norm_stats.json"),
        [0.40, 0.50, 0.60],
    ),
    "Blind_Grasping": (
        os.path.join(ASSETS_ROOT, "blind_grasping", "norm_stats.json"),
        [0.10, 0.15, 0.20, 0.30],
    ),
    "Grasp_Egg": (
        os.path.join(ASSETS_ROOT, "grasp_egg", "norm_stats.json"),
        [0.11, 0.12, 0.15, 0.20],
    ),
    "Unplugging": (
        os.path.join(ASSETS_ROOT, "unplugging", "norm_stats.json"),
        [0.15, 0.20, 0.25, 0.30],
    ),
}
# 手臂数与每条臂用于判断闭合的 state 维度组，对应 Pi0Config.stage_state_index。
#   单夹爪构型：NUM_ARMS=1、STAGE_STATE_GROUPS=[[7]]；
#   多自由度末端执行器：每臂给一组维度，脚本取该组在归一化空间的均值作为闭合信号，
#   与模型侧 Pi0._dynamic_route_stage_mask 的口径一致。
# 触觉按臂优先布局：双臂 40 维 = [臂0 的 20 维, 臂1 的 20 维]。
NUM_ARMS = 1
STAGE_STATE_GROUPS = [[7]]
# 每条臂参与接触 RMS 的手指下标，对应 Pi0Config.dynamic_route_contact_fingers。
# 长度必须等于 NUM_ARMS；某只手某根手指传感器损坏时在这里把它排除。
CONTACT_FINGER_GROUPS = [[0, 1, 2]]  # Thumb/index/middle
# 接触 RMS 固定只用三轴力 (fx, fy, fz)，与模型侧 pi0_config.NUM_CONTACT_FORCE_CHANNELS 一致。
# proximity 测的是接近程度而非接触力：它不领先接触，却会在「靠近但未触碰」时单独发火，
# 混进 RMS 只会在接近阶段制造假 CONTACT。
NUM_CONTACT_FORCE_CHANNELS = 3
NUM_FINGERS, PER_FINGER_DIM = 5, 4   # 每条手臂的手指数与每指维度
CONTACT_CHANNELS = list(range(min(NUM_CONTACT_FORCE_CHANNELS, PER_FINGER_DIM)))
DIM_PER_ARM = NUM_FINGERS * PER_FINGER_DIM


def qnorm(x, q01, q99):
    return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def load_episodes(name):
    files = sorted(glob.glob(os.path.join(DATA_ROOT, name, "data", "chunk-*", "episode_*.parquet")))
    episodes = []
    for f in files:
        df = pd.read_parquet(f, columns=["observation.state", "observation.tactile"])
        episodes.append((
            np.stack(df["observation.state"].to_numpy()),
            np.stack(df["observation.tactile"].to_numpy()),
        ))
    return episodes


def smoothed_hist(x, bins=200, sigma_bins=3, range_=None):
    hist, edges = np.histogram(x, bins=bins, range=range_)
    centers = (edges[:-1] + edges[1:]) / 2
    k = np.arange(-3 * sigma_bins, 3 * sigma_bins + 1)
    kernel = np.exp(-0.5 * (k / sigma_bins) ** 2)
    kernel /= kernel.sum()
    return centers, np.convolve(hist.astype(float), kernel, mode="same")


def find_valley(x, bins=200, range_=None):
    """Return the minimum between two major histogram peaks as (valley, significance)."""
    centers, smooth = smoothed_hist(x, bins=bins, range_=range_)
    peaks = [i for i in range(1, len(smooth) - 1)
             if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1] and smooth[i] > 0]
    if len(peaks) < 2:
        return None, 0.0
    lo, hi = sorted(sorted(peaks, key=lambda i: -smooth[i])[:2])
    valley_i = lo + int(np.argmin(smooth[lo:hi + 1]))
    sig = 1 - smooth[valley_i] / min(smooth[lo], smooth[hi])
    return float(centers[valley_i]), float(sig)


def closure_signal(state, s_q01, s_q99, arm):
    """该臂的闭合信号：归一化 state 在这组维度上的均值。

    与模型侧 Pi0._dynamic_route_stage_mask 口径一致 —— 单夹爪构型只有一个维度时
    均值就是它本身，多自由度末端执行器则把整组维度压成一个标量。
    """
    dims = STAGE_STATE_GROUPS[arm]
    return qnorm(state, s_q01, s_q99)[:, dims].mean(axis=1)


def calibrate_arm(arm, episodes, state, tactile, s_q01, s_q99, t_q01, t_q99, cand_thrs):
    """标定单条手臂的门控参数，返回 (static_threshold, baseline)。

    双臂时本函数对每条臂各调用一次：闭合信号取该臂自己那组 state 维度，
    触觉只取该臂那 20 维切片，接触 RMS 只用该臂配置的手指和三轴力通道。
    模型侧 Pi0._dynamic_route_stage_mask 也是逐臂独立判断的，两边口径一致。
    """
    stage_dims = STAGE_STATE_GROUPS[arm]
    contact_fingers = CONTACT_FINGER_GROUPS[arm]
    arm_slice = slice(arm * DIM_PER_ARM, (arm + 1) * DIM_PER_ARM)
    tactile_arm = tactile[:, arm_slice]
    t_q01_arm, t_q99_arm = t_q01[arm_slice], t_q99[arm_slice]

    # ---- 1. OPEN -> PRE_CONTACT threshold from the normalized closure histogram ----
    stage_signal = closure_signal(state, s_q01, s_q99, arm)
    static_threshold, threshold_sig = find_valley(stage_signal)
    open_mask = stage_signal <= static_threshold

    # ---- 2. baseline: per-dimension median over OPEN-stage frames ----
    # baseline 仍然覆盖该臂全部 20 维（模型侧按 tactile_dim 长度读取），
    # 只是下面的 RMS 只取其中的力通道。
    tac = qnorm(tactile_arm, t_q01_arm, t_q99_arm)
    baseline = np.round(np.median(tac[open_mask], axis=0), 3)

    # ---- 3. RMS deviation over the configured fingers, force channels only ----
    def contact_rms(t_raw):
        dev = (qnorm(t_raw, t_q01_arm, t_q99_arm) - baseline).reshape(
            -1, NUM_FINGERS, PER_FINGER_DIM
        )
        sel = dev[:, contact_fingers, :][:, :, CONTACT_CHANNELS]
        return np.sqrt(np.mean(sel ** 2, axis=(-2, -1)))

    rms = contact_rms(tactile_arm)
    rms_open, rms_non_open = rms[open_mask], rms[~open_mask]

    if NUM_ARMS > 1:
        print(f"  --- arm {arm} (closure = mean(state{stage_dims}), "
              f"tactile[{arm_slice.start}:{arm_slice.stop}], fingers={contact_fingers}) ---")
    print(f"  static_route_activation_threshold = {static_threshold:.3f}  "
          f"(valley sig={threshold_sig:.2f}, OPEN ratio={open_mask.mean():.1%})")
    print(f"  OPEN RMS: p50={np.percentile(rms_open, 50):.3f} "
          f"p95={np.percentile(rms_open, 95):.3f} "
          f"p99={np.percentile(rms_open, 99):.3f} <- no-contact noise upper range")
    print(f"  non-OPEN RMS deciles(10..90): "
          f"{np.array2string(np.percentile(rms_non_open, np.arange(10, 100, 10)), precision=3)}")
    v_all, sig_all = find_valley(rms, range_=(0, np.percentile(rms, 99)))
    v_non_open, sig_non_open = find_valley(
        rms_non_open, range_=(0, np.percentile(rms_non_open, 99))
    )
    print(f"  Reference valleys: all={v_all} (sig={sig_all:.2f})  "
          f"non-OPEN={v_non_open} (sig={sig_non_open:.2f})")
    for thr in cand_thrs:
        switches = []
        n_contact_eps = 0
        for s, t in episodes:
            dynamic_route_active = (
                (closure_signal(s, s_q01, s_q99, arm) > static_threshold)
                & (contact_rms(t[:, arm_slice]) > thr)
            )
            switches.append(int(np.abs(np.diff(dynamic_route_active.astype(int))).sum()))
            n_contact_eps += int(dynamic_route_active.any())
        print(f"  dynamic_route_activation_threshold={thr}: "
              f"inferred CONTACT in non-OPEN={(rms_non_open > thr).mean():.1%}  "
              f"OPEN false activation={(rms_open > thr).mean():.1%}  "
              f"gate switches/episode p50={np.percentile(switches, 50):.0f} "
              f"p90={np.percentile(switches, 90):.0f}  "
              f"episodes with contact={n_contact_eps}/{len(episodes)}")
    return static_threshold, baseline


def main():
    assert len(STAGE_STATE_GROUPS) == NUM_ARMS, (
        f"STAGE_STATE_GROUPS 有 {len(STAGE_STATE_GROUPS)} 组，但 NUM_ARMS={NUM_ARMS}"
    )
    assert len(CONTACT_FINGER_GROUPS) == NUM_ARMS, (
        f"CONTACT_FINGER_GROUPS 有 {len(CONTACT_FINGER_GROUPS)} 组，但 NUM_ARMS={NUM_ARMS}"
    )
    for name, (stats_path, cand_thrs) in DATASETS.items():
        stats = json.load(open(stats_path))["norm_stats"]
        s_q01, s_q99 = np.array(stats["state"]["q01"]), np.array(stats["state"]["q99"])
        t_q01, t_q99 = np.array(stats["tactile"]["q01"]), np.array(stats["tactile"]["q99"])

        episodes = load_episodes(name)
        state = np.concatenate([s for s, _ in episodes])
        tactile = np.concatenate([t for _, t in episodes])
        expected_dim = NUM_ARMS * DIM_PER_ARM
        assert tactile.shape[-1] == expected_dim, (
            f"{name} 的触觉维度是 {tactile.shape[-1]}，但 NUM_ARMS={NUM_ARMS} 期望 {expected_dim}"
        )

        print(f"\n===== {name}  ({len(episodes)} episodes, {len(state)} frames, "
              f"{NUM_ARMS} arm(s)) =====")
        # 逐臂标定：两条臂的传感器批次和归一化区间不同，阈值和 baseline 必须各标各的。
        static_thresholds, baselines = [], []
        for arm in range(NUM_ARMS):
            static_threshold, baseline = calibrate_arm(
                arm, episodes, state, tactile, s_q01, s_q99, t_q01, t_q99, cand_thrs
            )
            static_thresholds.append(static_threshold)
            baselines.append(baseline)

        # ---- 汇总成可直接粘进 training/config.py 的形式 ----
        print("  ---- 粘贴到 training/config.py 的 _XXX_STAGE_AWARE_GATE ----")
        if NUM_ARMS == 1:
            print(f"  static_route_activation_threshold = {static_thresholds[0]:.3f}")
            bl = ", ".join(f"{v:g}" for v in baselines[0])
            print(f"  dynamic_route_contact_baseline = ({bl})")
        else:
            thr_str = ", ".join(f"{v:.3f}" for v in static_thresholds)
            groups = tuple(tuple(g) for g in STAGE_STATE_GROUPS)
            print(f"  stage_state_index = {groups}")
            print(f"  dynamic_route_contact_fingers = {tuple(tuple(g) for g in CONTACT_FINGER_GROUPS)}")
            print(f"  static_route_activation_threshold = ({thr_str})")
            # baseline 按臂优先顺序拼接成 NUM_ARMS * DIM_PER_ARM 维，与模型侧布局一致。
            bl = ", ".join(f"{v:g}" for arm_bl in baselines for v in arm_bl)
            print(f"  dynamic_route_contact_baseline = ({bl})")
            print("  dynamic_route_activation_threshold = (臂0 阈值, 臂1 阈值)  # 从上面各臂的候选中挑")


if __name__ == "__main__":
    main()
