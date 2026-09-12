"""Configuration for the DuoTac-VLA dual-route tactile framework."""

import dataclasses

import flax.nnx as nnx
from typing_extensions import override

from openpi.models.duotac_vla import DuoTacVLA
from openpi.models.pi0_config import Pi0Config, TactileMode
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class DuoTacVLAConfig(Pi0Config):
    """Configure tactile routes and stage-aware activation for DuoTac-VLA."""

    tactile_mode: TactileMode = TactileMode.DUAL

    @override
    def create(self, rng: at.KeyArrayLike) -> DuoTacVLA:
        return DuoTacVLA(self, rngs=nnx.Rngs(rng))


__all__ = ["DuoTacVLAConfig", "TactileMode"]
