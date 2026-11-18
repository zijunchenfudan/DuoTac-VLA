"""Configuration for the DuoTac-VLA dual-route tactile framework."""

import dataclasses

import flax.nnx as nnx
from typing_extensions import override

from openpi.models.duotac_vla import DuoTacVLA
from openpi.models.pi0_config import Pi0Config
from openpi.models.pi0_config import TactileMode
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class DuoTacVLAConfig(Pi0Config):
    """Configure tactile routes for DuoTac-VLA.

    The dataset still stores 5 fingers × (Fx, Fy, Fz, proximity). The model keeps
    thumb, index, and middle finger force only, which is 9 values per arm.
    """

    tactile_mode: TactileMode = TactileMode.DUAL
    predict_future_tactile: bool = True
    tactile_drop_proximity: bool = True
    tactile_finger_indices: tuple[int, ...] | None = (0, 1, 2)

    @override
    def create(self, rng: at.KeyArrayLike) -> DuoTacVLA:
        return DuoTacVLA(self, rngs=nnx.Rngs(rng))


__all__ = ["DuoTacVLAConfig", "TactileMode"]
