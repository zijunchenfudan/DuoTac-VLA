"""RTC 的 prefix attention 权重，逐行对齐 LeRobot 的 RTCProcessor.get_prefix_weights。

权重在模型外面算好再传进 sample_actions，这样 schedule / inference_delay /
execution_horizon 都不会变成 jit 的静态参数。
"""

import math

import numpy as np

SCHEDULES = ("zeros", "ones", "linear", "exp")


def _linweights(start: int, end: int, total: int) -> np.ndarray:
    skip_steps_at_end = max(total - end, 0)
    linspace_steps = total - skip_steps_at_end - start
    if end <= start or linspace_steps <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.linspace(1.0, 0.0, linspace_steps + 2, dtype=np.float32)[1:-1]


def get_prefix_weights(start: int, end: int, total: int, schedule: str = "exp") -> np.ndarray:
    """start = inference_delay（这几步硬钉成 1），end = execution_horizon（之后归零）。"""
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    start = min(start, end)

    if schedule == "zeros":
        w = np.zeros(total, dtype=np.float32)
        w[:start] = 1.0
        return w
    if schedule == "ones":
        w = np.ones(total, dtype=np.float32)
        w[end:] = 0.0
        return w

    lin = _linweights(start, end, total)
    if schedule == "exp":
        lin = lin * np.expm1(lin) / (math.e - 1.0)
    zeros_len = total - end
    if zeros_len > 0:
        lin = np.concatenate([lin, np.zeros(zeros_len, dtype=np.float32)])
    ones_len = min(start, total)
    if ones_len > 0:
        lin = np.concatenate([np.ones(ones_len, dtype=np.float32), lin])
    return lin[:total].astype(np.float32)
