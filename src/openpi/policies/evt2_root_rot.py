"""Root-orientation helpers for evt2 (6D rotation, heading canonicalize, yaw aug).

Diagnosis on evt2 whole-body data showed:
  - IMU (state) and master/GMR (action) root frames differ mainly by a
    *per-episode nearly-constant yaw offset* (tilt agrees to ~1 degree).
  - Absolute cross-episode geodesic is dominated by that yaw; after removing
    each stream's own episode-init yaw, state/action agree to ~3 degrees.

Training therefore heading-canonicalizes both streams by their own episode-init
yaw (roll/pitch stay gravity-absolute), then optionally applies a shared random
yaw so the model does not rely on the narrow init-heading coverage of the data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

# EVT2 全身 47 维布局里 root 姿态 (rot6d) 占最后 6 维：
#   [0:29] master29 关节, [29:35] 左手末端执行器, [35:41] 右手末端执行器, [41:47] root rot6d
ROOT_ROT_SLICE = slice(41, 47)
ROOT_ROT_DIM = 6


def rot6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 3, 3) via Gram-Schmidt on the first two columns."""
    d6 = np.asarray(d6, dtype=np.float64)
    a1, a2 = d6[..., 0:3], d6[..., 3:6]
    b1 = a1 / np.clip(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8, None)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / np.clip(np.linalg.norm(a2, axis=-1, keepdims=True), 1e-8, None)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6) using the first two columns."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[..., 0], R[..., 1]], axis=-1).astype(np.float32)


def yaw_from_matrix(R: np.ndarray) -> np.ndarray:
    """Extract ZYX yaw (rotation about world Z) from (..., 3, 3) matrices."""
    R = np.asarray(R, dtype=np.float64)
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def yaw_from_rot6d(d6: np.ndarray) -> np.ndarray:
    return yaw_from_matrix(rot6d_to_matrix(d6))


def rz_matrix(yaw: np.ndarray | float) -> np.ndarray:
    """Yaw (rad) -> (..., 3, 3) rotation about Z."""
    yaw = np.asarray(yaw, dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    z = np.zeros_like(c)
    o = np.ones_like(c)
    row0 = np.stack([c, -s, z], axis=-1)
    row1 = np.stack([s, c, z], axis=-1)
    row2 = np.stack([z, z, o], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def apply_left_yaw_rot6d(d6: np.ndarray, yaw: float | np.ndarray) -> np.ndarray:
    """Return rot6d of Rz(yaw) @ R(d6). Broadcasts yaw over a leading horizon dim."""
    R = rot6d_to_matrix(d6)
    Rz = rz_matrix(yaw)
    if Rz.ndim == 2 and R.ndim == 3:
        R_out = np.einsum("ij,njk->nik", Rz, R)
    elif Rz.ndim == R.ndim:
        R_out = Rz @ R
    else:
        R_out = np.einsum("ij,...jk->...ik", Rz, R)
    return matrix_to_rot6d(R_out)


def remove_yaw_rot6d(d6: np.ndarray, yaw: float) -> np.ndarray:
    """Heading-canonicalize: Rz(-yaw) @ R."""
    return apply_left_yaw_rot6d(d6, -float(yaw))


def tilt_geodesic_deg(d6_a: np.ndarray, d6_b: np.ndarray) -> np.ndarray:
    """Geodesic angle (deg) after removing each rotation's own yaw (tilt-only)."""
    Ra, Rb = rot6d_to_matrix(d6_a), rot6d_to_matrix(d6_b)
    ya, yb = yaw_from_matrix(Ra), yaw_from_matrix(Rb)
    Ta = np.einsum("...ij,...jk->...ik", rz_matrix(-ya), Ra)
    Tb = np.einsum("...ij,...jk->...ik", rz_matrix(-yb), Rb)
    tr = np.einsum("...ij,...ij->...", Ta, Tb)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def yaw_error_deg(d6_a: np.ndarray, d6_b: np.ndarray) -> np.ndarray:
    """Signed yaw difference (deg) wrapped to [-180, 180]."""
    err = yaw_from_rot6d(d6_a) - yaw_from_rot6d(d6_b)
    err = (err + np.pi) % (2 * np.pi) - np.pi
    return np.degrees(err)


def set_root_rot6d(vec: np.ndarray, root: np.ndarray, root_slice: slice = ROOT_ROT_SLICE) -> np.ndarray:
    """Replace the root-rot slice of a state/action vector (copy)."""
    out = np.array(vec, dtype=np.float32, copy=True)
    out[..., root_slice] = np.asarray(root, dtype=np.float32)
    return out


def save_heading_init_yaw(path: Path, yaw_state: np.ndarray, yaw_action: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "init_yaw_state_rad": np.asarray(yaw_state, dtype=np.float64).tolist(),
        "init_yaw_action_rad": np.asarray(yaw_action, dtype=np.float64).tolist(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logging.info("Wrote heading init yaw for %d episodes to %s", len(yaw_state), path)


def load_heading_init_yaw(path: Path) -> tuple[tuple[float, ...], tuple[float, ...]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return (
        tuple(float(x) for x in payload["init_yaw_state_rad"]),
        tuple(float(x) for x in payload["init_yaw_action_rad"]),
    )
