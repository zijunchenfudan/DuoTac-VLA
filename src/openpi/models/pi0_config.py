import dataclasses
from typing import TYPE_CHECKING, Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0

from enum import Enum

class TactileMode(str, Enum):
    """Whether tactile history tokens are passed to the action expert.

    DYNAMIC and DUAL both enable that encoder. The language prompt stays the
    official Pi0.5 format and does not include tactile values. NONE disables
    tactile injection.
    """

    NONE = "NONE"
    DYNAMIC = "DYNAMIC"
    DUAL = "DUAL"


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    # ===================== Tactile configuration =====================
    tactile_mode: TactileMode = TactileMode.NONE
    # 手臂（手）数量：1 = 单臂，2 = 双臂。触觉输入按「臂优先」布局拼接：
    #   单臂 [臂0的 F*D 维]，双臂 [臂0的 F*D 维, 臂1的 F*D 维]。
    tactile_num_arms: int = 1
    # 未裁剪时的占位。DuoTac 会改成每臂 3 指 × Fx Fy Fz：单臂 9 维、3 个 token，双臂 18 维、6 个 token。
    tactile_dim: int = 20
    tactile_num_fingers: int = 5          # 每条手臂进入模型的手指数（不是总数）
    tactile_per_finger_dim: int = 4      # 数据集原始通道含 proximity；模型只保留 Fx, Fy, Fz
    dynamic_hidden_dim: int = 256        # Dynamic-route MLP hidden width
    # 数据集里每条手臂的原始布局。模型看到的是裁剪之后的维度。
    tactile_raw_num_fingers: int = 5
    tactile_raw_per_finger_dim: int = 4
    # None 表示保留数据集里的每根手指。DuoTac 默认只留拇指、食指、中指。
    tactile_finger_indices: tuple[int, ...] | None = None
    # Whether to drop each finger's last dimension (proximity).
    # When True, per_finger_dim changes from 4 to 3. Combined with a 3-finger
    # selection this takes a single arm from 20 dims to 9.
    # SelectTactileChannels drops the raw dimensions before Normalize. Existing
    # per-dimension norm stats are sliced with the same indices.
    tactile_drop_proximity: bool = False
    # ---------- Dynamic-route temporal controls ----------
    # Number of causal frames (including the current one), ordered oldest to newest.
    # Each finger's H * tactile_per_finger_dim values are concatenated into the MLP.
    dynamic_history_len: int = 1
    # Distance in dataset frames between consecutive history samples.
    # The oldest sample is t - (dynamic_history_len - 1) * dynamic_history_stride.
    dynamic_history_stride: int = 1
    # DYNAMIC and DUAL pass the history window to the action-expert encoder.
    # Auxiliary prediction is training-only. Legacy representation mode uses a
    # stop-gradient next-frame target. Force-flow mode encodes NOISY future
    # forces in a separate pass; action generation never reads future forces.
    predict_future_tactile: bool = False
    # representation: legacy next-frame cosine target; force_flow: shared-encoder
    # flow matching on H future force samples, spaced at dynamic_history_stride.
    future_tactile_prediction_mode: Literal["representation", "force_flow"] = "representation"
    future_tactile_repr_dim: int = 64
    future_tactile_loss_weight: float = 0.1

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        assert self.tactile_num_arms >= 1, (
            f"tactile_num_arms ({self.tactile_num_arms}) must be >= 1"
        )
        if self.tactile_finger_indices is not None:
            if len(self.tactile_finger_indices) < 1:
                raise ValueError("tactile_finger_indices must keep at least one finger.")
            if any(i < 0 or i >= self.tactile_raw_num_fingers for i in self.tactile_finger_indices):
                raise ValueError(
                    f"tactile_finger_indices {self.tactile_finger_indices} fall outside "
                    f"0..{self.tactile_raw_num_fingers - 1}."
                )
            object.__setattr__(self, "tactile_num_fingers", len(self.tactile_finger_indices))
        # Dropping proximity, or keeping a subset of fingers, changes the model width.
        # Override before the consistency assertion so callers need not synchronize both fields.
        keeps_subset = self.tactile_finger_indices is not None and tuple(self.tactile_finger_indices) != tuple(
            range(self.tactile_raw_num_fingers)
        )
        if self.tactile_drop_proximity:
            object.__setattr__(self, "tactile_per_finger_dim", 3)
        if self.tactile_drop_proximity or keeps_subset:
            object.__setattr__(
                self,
                "tactile_dim",
                self.tactile_num_arms * self.tactile_num_fingers * self.tactile_per_finger_dim,
            )
        # Validate dimensional consistency.
        expected_tactile_dim = (
            self.tactile_num_arms * self.tactile_num_fingers * self.tactile_per_finger_dim
        )
        assert self.tactile_dim == expected_tactile_dim, (
            f"tactile_dim ({self.tactile_dim}) != num_arms ({self.tactile_num_arms}) * "
            f"num_fingers ({self.tactile_num_fingers}) * per_finger_dim ({self.tactile_per_finger_dim})"
        )
        assert self.dynamic_history_len >= 1, (
            f"dynamic_history_len ({self.dynamic_history_len}) must be >= 1"
        )
        if self.dynamic_history_stride < 1:
            raise ValueError("dynamic_history_stride must be >= 1")
        if self.future_tactile_prediction_mode not in ("representation", "force_flow"):
            raise ValueError("Unknown future_tactile_prediction_mode")
        if self.use_future_force_prediction and not self.pi05:
            raise ValueError("Shared-encoder future force flow requires pi05=True")
        if (
            self.use_future_tactile_prediction
            and not self.use_future_force_prediction
            and self.dynamic_history_len > 1
            and self.dynamic_history_stride != 1
        ):
            # A shifted t+1 target window needs intermediate frames absent from a sparse history.
            raise ValueError("Future tactile prediction requires dynamic_history_stride=1 for multi-frame histories")
        assert self.future_tactile_repr_dim >= 1, (
            f"future_tactile_repr_dim ({self.future_tactile_repr_dim}) must be >= 1"
        )
        assert self.future_tactile_loss_weight >= 0.0, (
            f"future_tactile_loss_weight ({self.future_tactile_loss_weight}) must be non-negative"
        )
        if self.use_tactile and (self.tactile_num_fingers != 3 or self.tactile_per_finger_dim != 3):
            raise ValueError(
                "The tactile encoder keeps thumb, index, and middle finger Fx, Fy, Fz, "
                "which is 3 tokens per arm. "
                f"Got {self.tactile_num_fingers} fingers and {self.tactile_per_finger_dim} channels."
            )

    # ---- Convenience properties ----
    @property
    def tactile_total_fingers(self) -> int:
        """所有手臂的手指总数，也就是触觉 token 数。每臂 3 个（拇指、食指、中指），双臂为 6 个。"""
        return self.tactile_num_arms * self.tactile_num_fingers

    @property
    def tactile_dim_per_arm(self) -> int:
        """单条手臂进入模型的触觉维度（原始 20；三指三轴力为 9）。"""
        return self.tactile_num_fingers * self.tactile_per_finger_dim

    def tactile_kept_raw_indices(self) -> tuple[int, ...] | None:
        """Raw dataset indices kept for each arm, or None when the layout is unchanged.

        Dataset order is arm-major, then finger-major: Fx, Fy, Fz, proximity.
        """
        fingers = (
            tuple(range(self.tactile_raw_num_fingers))
            if self.tactile_finger_indices is None
            else tuple(self.tactile_finger_indices)
        )
        channel_count = self.tactile_raw_per_finger_dim - (1 if self.tactile_drop_proximity else 0)
        channels = tuple(range(channel_count))
        if fingers == tuple(range(self.tactile_raw_num_fingers)) and channels == tuple(
            range(self.tactile_raw_per_finger_dim)
        ):
            return None
        arm_stride = self.tactile_raw_num_fingers * self.tactile_raw_per_finger_dim
        kept: list[int] = []
        for arm in range(self.tactile_num_arms):
            for finger in fingers:
                for channel in channels:
                    kept.append(arm * arm_stride + finger * self.tactile_raw_per_finger_dim + channel)
        return tuple(kept)

    @property
    def use_tactile(self) -> bool:
        """Whether tactile signals are enabled."""
        return self.tactile_mode != TactileMode.NONE

    @property
    def use_dynamic_route(self) -> bool:
        """Whether tactile history tokens are injected into the Action Expert."""
        return self.tactile_mode in (TactileMode.DYNAMIC, TactileMode.DUAL)

    @property
    def use_future_tactile_prediction(self) -> bool:
        """Whether the auxiliary prediction task is active for this route selection."""
        return self.predict_future_tactile and self.use_dynamic_route

    @property
    def use_future_force_prediction(self) -> bool:
        return self.use_future_tactile_prediction and self.future_tactile_prediction_mode == "force_flow"

    @property
    def future_tactile_offsets(self) -> tuple[int, ...]:
        if not self.use_future_tactile_prediction:
            return ()
        if self.use_future_force_prediction:
            return tuple(i * self.dynamic_history_stride for i in range(1, self.dynamic_history_len + 1))
        return (1,)

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        if self.dynamic_history_len > 1:
            tactile_shape = [batch_size, self.dynamic_history_len, self.tactile_dim]
        else:
            tactile_shape = [batch_size, self.tactile_dim]

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tactile=(
                    jax.ShapeDtypeStruct(tactile_shape, jnp.float32)
                    if self.use_tactile else None
                ),
                future_tactile=(
                    jax.ShapeDtypeStruct([batch_size, len(self.future_tactile_offsets), self.tactile_dim], jnp.float32)
                    if self.use_future_tactile_prediction else None
                ),
                future_tactile_mask=(
                    jax.ShapeDtypeStruct([batch_size, len(self.future_tactile_offsets)], jnp.bool_)
                    if self.use_future_force_prediction else None
                ),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
