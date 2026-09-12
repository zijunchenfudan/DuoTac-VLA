"""DuoTac-VLA model entry point built on the pretrained Pi0 architecture."""

from openpi.models.pi0 import Pi0


class DuoTacVLA(Pi0):
    """Pretrained VLA with temporally decoupled routes and stage-aware tactile gating."""
