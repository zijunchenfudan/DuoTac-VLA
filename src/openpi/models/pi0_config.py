import dataclasses
from typing import TYPE_CHECKING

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
    """Select the temporally decoupled tactile routes used by DuoTac-VLA.

    STATIC injects the discretized current tactile frame into the language prompt.
    DYNAMIC extracts short-horizon contact dynamics with DynamicTactileEncoder and injects the
    resulting per-finger tokens into the Action Expert suffix. DUAL enables both
    routes, while NONE disables tactile injection.
    """

    NONE = "NONE"
    STATIC = "STATIC"
    DYNAMIC = "DYNAMIC"
    DUAL = "DUAL"


# 接触判据只看三轴力 (fx, fy, fz)：每指前三个通道。proximity 等其余通道不参与 RMS。
NUM_CONTACT_FORCE_CHANNELS = 3


def per_arm_contact_rms(tactile, *, num_fingers, baseline, finger_groups, channels, xp):
    """逐臂计算接触 RMS：相对无接触基线的偏差，在选定手指和力通道上取均方根。

    Args:
        tactile: [..., A*F, D]，已按 per-finger 展开的归一化触觉。
        num_fingers: 每条手臂的手指数 F。
        baseline: 长度 A*F*D 的无接触基线，None 表示不减基线。
        finger_groups: 每臂一组臂内手指下标，长度即臂数。
        channels: 参与 RMS 的指内通道下标。
        xp: numpy 或 jax.numpy —— 两边用同一套逻辑，避免模型与 tokenizer 判据漂移。
    Returns:
        长度为臂数的列表，每项形状 [...]（去掉了手指和通道两个轴）。

    STATIC 与 DYNAMIC 两条路由都以它作为「是否接触」的判据，只是 STATIC 只看当前帧、
    DYNAMIC 取历史窗口内的峰值。
    """
    num_arms = len(finger_groups)
    per_finger_dim = tactile.shape[-1]
    x = xp.reshape(tactile, (*tactile.shape[:-2], num_arms, num_fingers, per_finger_dim))
    if baseline is not None:
        b = xp.reshape(
            xp.asarray(baseline, dtype=x.dtype), (num_arms, num_fingers, per_finger_dim)
        )
        x = x - b
    channels = list(channels)
    return [
        xp.sqrt(xp.mean(xp.square(x[..., arm, :, :][..., list(fingers), :][..., channels]), axis=(-2, -1)))
        for arm, fingers in enumerate(finger_groups)
    ]


def broadcast_per_arm(value, num_arms: int, name: str) -> tuple:
    """把「标量或逐臂序列」的字段统一成长度为 num_arms 的元组。

    标量表示所有手臂共用同一个值；序列必须每臂一个值。
    单臂配置因此完全不用改写，双臂只需把需要区分的字段写成元组。
    """
    if isinstance(value, (tuple, list)):
        if len(value) != num_arms:
            raise ValueError(f"{name} 有 {len(value)} 个元素，但 tactile_num_arms={num_arms}")
        return tuple(value)
    return (value,) * num_arms


def per_arm_index_groups(
    value, num_arms: int, name: str, *, flat_is_per_arm: bool
) -> tuple[tuple[int, ...], ...]:
    """把「下标 / 下标组」的字段统一成 num_arms 个下标元组。

    嵌套写法在两种字段上含义一致：每臂一组下标，组数必须等于 num_arms。
        ((31, 32, 33, 34), (37, 38, 39, 40)) -> 左臂用前一组、右臂用后一组

    扁平整数序列的含义由 flat_is_per_arm 决定，因为两类字段的自然默认不同：
        flat_is_per_arm=True （stage_state_index）：长度等于臂数时按「每臂一个维度」解析，
            这样单夹爪构型的 (7, 15) 仍然表示左臂看 state[7]、右臂看 state[15]。
        flat_is_per_arm=False（dynamic_route_contact_fingers）：扁平序列一律表示
            「所有臂共用这一组手指」，(0, 1, 2) 就是两臂都用拇指/食指/中指；
            要按臂区分必须显式嵌套。
    """
    if isinstance(value, int):
        return ((value,),) * num_arms
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError(f"{name} 必须是整数或非空序列，当前为 {value!r}")

    if all(isinstance(v, (tuple, list)) for v in value):
        if len(value) != num_arms:
            raise ValueError(f"{name} 给了 {len(value)} 组下标，但 tactile_num_arms={num_arms}")
        groups = tuple(tuple(int(i) for i in g) for g in value)
        if any(not g for g in groups):
            raise ValueError(f"{name} 中存在空的下标组：{value!r}")
        return groups

    if any(isinstance(v, (tuple, list)) for v in value):
        raise ValueError(f"{name} 不能混用整数和下标组：{value!r}")

    ints = tuple(int(v) for v in value)
    if flat_is_per_arm and num_arms > 1:
        if len(ints) != num_arms:
            raise ValueError(
                f"{name} 是扁平序列时长度必须等于 tactile_num_arms={num_arms}（每臂一个维度），"
                f"要给每臂一组维度请写成嵌套元组，当前为 {value!r}"
            )
        return tuple((i,) for i in ints)
    return (ints,) * num_arms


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
    # 触觉总维度 = num_arms * num_fingers * per_finger_dim（单臂 20，双臂 40）。
    tactile_dim: int = 20
    tactile_num_fingers: int = 5          # 每条手臂的手指数（不是总数）
    tactile_per_finger_dim: int = 4      # Fx, Fy, Fz, proximity
    dynamic_hidden_dim: int = 256        # Dynamic-route MLP hidden width
    # Whether to drop each finger's last dimension (proximity).
    # When True, per_finger_dim changes from 4 to 3 and tactile_dim from 20 to 15
    # (双臂则从 40 变为 30)。
    # DropTactileProximity reads the same switch and drops the corresponding raw-data
    # dimensions, keeping normalization statistics aligned with model input. Recompute
    # normalization statistics after changing this switch.
    tactile_drop_proximity: bool = False
    # ---------- Dynamic-route temporal controls ----------
    # History length: 1 = current frame only; >1 = current plus history_len - 1 past frames.
    dynamic_history_len: int = 1
    # STATIC uses only the current frame (t[-1]); DYNAMIC uses the configured history window.

    # ---------- Stage-aware dual-route gating ----------
    # The task stage is inferred from gripper state and tactile contact intensity:
    #   OPEN:        neither route is active;
    #   PRE_CONTACT: STATIC is active to provide instantaneous contact evidence to the VLM;
    #   CONTACT:     STATIC and DYNAMIC are both active for reasoning and low-level control.
    # 双臂时阶段是逐臂独立判断的：左手可能已经在抓、右手还张着，
    # 因此下面三个字段既可以写成标量（所有臂共用），也可以写成逐臂元组。
    stage_aware_gating_enabled: bool = True
    # 判断「离开 OPEN 阶段」所依据的 state 维度，按臂给出。
    #   单夹爪构型：7 或每臂一个下标 (7, 15)；
    #   多自由度末端执行器：每臂一组下标，例如 EVT2 的
    #       ((31, 32, 33, 34), (37, 38, 39, 40))
    # 一组多个维度时，取这些维在归一化空间的均值作为该臂的「闭合信号」再与阈值比较；
    # 只有一个维度时均值就是它本身，所以单夹爪配置行为不变。
    # 双臂必须显式按臂给出，写成标量会在 __post_init__ 报错。
    stage_state_index: int | tuple[int, ...] | tuple[tuple[int, ...], ...] = 7
    # Threshold at which the gripper leaves the OPEN stage and activates the STATIC route.
    # 双臂的夹爪归一化区间通常不同，建议逐臂标定后写成元组。
    static_route_activation_threshold: float | tuple[float, ...] = -0.90
    # Threshold for entering the CONTACT stage and activating the DYNAMIC route. It is applied
    # to the peak RMS deviation from dynamic_route_contact_baseline over the tactile history.
    # 双臂时对每条臂各自的 RMS 分别比较；标量表示两臂共用同一阈值。
    dynamic_route_activation_threshold: float | tuple[float, ...] = 0.30
    # No-contact baseline in normalized tactile space (length = tactile_dim): per-dimension
    # median over open-gripper frames. After quantile normalization the no-contact rest values
    # differ and are often near -1, so RMS on normalized values cannot distinguish contact unless
    # the baseline is subtracted. None uses a zero baseline (equivalent to no subtraction).
    # 双臂时长度为 40，按臂优先顺序排列（前 20 维臂0、后 20 维臂1）。
    dynamic_route_contact_baseline: tuple[float, ...] | None = None
    # Finger indices used for contact detection (0=thumb, 1=index, 2=middle, 3=ring, 4=little).
    # The thumb, index, and middle fingers are the primary contact fingers in real grasps. Ring
    # and little fingers often do not contact and are noisy, so RMS uses only the first three.
    # 下标是「臂内」手指编号，取值范围 [0, tactile_num_fingers)。扁平序列表示两臂共用同一组手指；
    # 要按臂区分（例如某只手某根手指的传感器损坏）必须显式嵌套，如 ((0, 1, 2), (1, 2, 3))。
    dynamic_route_contact_fingers: tuple[int, ...] | tuple[tuple[int, ...], ...] = (0, 1, 2)
    # 接触 RMS 固定只用三轴力 (fx, fy, fz)，不含 proximity，不提供开关。
    # 理由与原始量级无关（触觉整体过 q01-q99 归一化），而是 proximity 测的是接近程度：
    # 在 wbc_pick 上实测它在接触前 15~5 帧只变化 +0.004（不领先接触），却会在「靠近但未触碰」
    # 时单独发火 —— 相对无接触基线的偏差在非接触时 p95=0.795、接触时中位仅 0.077，与接触呈
    # 反向关系；三轴力的分离比则是 5-10 倍。混进 RMS 只会在接近阶段制造假 CONTACT。
    # 这只影响门控判据，proximity 仍然是模型输入的一部分（它携带三轴力没有的接近信息）；
    # 要连输入一起去掉用 tactile_drop_proximity。见 NUM_CONTACT_FORCE_CHANNELS。

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        assert self.tactile_num_arms >= 1, (
            f"tactile_num_arms ({self.tactile_num_arms}) must be >= 1"
        )
        # Dropping proximity forces per_finger_dim=3 and tactile_dim=num_arms*num_fingers*3.
        # Override before the consistency assertion so callers need not synchronize both fields.
        if self.tactile_drop_proximity:
            object.__setattr__(self, "tactile_per_finger_dim", 3)
            object.__setattr__(
                self, "tactile_dim", self.tactile_num_arms * self.tactile_num_fingers * 3
            )
        # Validate dimensional consistency.
        expected_tactile_dim = (
            self.tactile_num_arms * self.tactile_num_fingers * self.tactile_per_finger_dim
        )
        assert self.tactile_dim == expected_tactile_dim, (
            f"tactile_dim ({self.tactile_dim}) != num_arms ({self.tactile_num_arms}) * "
            f"num_fingers ({self.tactile_num_fingers}) * per_finger_dim ({self.tactile_per_finger_dim})"
        )
        # 双臂必须显式给出每条臂的夹爪下标，否则两条臂会静默共用同一个 state 维度。
        if self.tactile_num_arms > 1 and not isinstance(self.stage_state_index, (tuple, list)):
            raise ValueError(
                f"tactile_num_arms={self.tactile_num_arms} 时 stage_state_index 必须逐臂指定，"
                f"例如 (7, 15)，当前为标量 {self.stage_state_index}"
            )
        # 提前触发逐臂展开，把长度不匹配的配置在构造期就暴露出来。
        _ = (
            self.stage_state_indices,
            self.static_route_activation_thresholds,
            self.dynamic_route_activation_thresholds,
        )
        # Validate parameter values.
        assert self.dynamic_history_len >= 1, (
            f"dynamic_history_len ({self.dynamic_history_len}) must be >= 1"
        )
        if self.dynamic_route_contact_baseline is not None:
            assert len(self.dynamic_route_contact_baseline) == self.tactile_dim, (
                f"dynamic_route_contact_baseline length ({len(self.dynamic_route_contact_baseline)}) "
                f"!= tactile_dim ({self.tactile_dim})"
            )
        assert self.dynamic_route_contact_fingers, "dynamic_route_contact_fingers must not be empty"
        for arm, fingers in enumerate(self.dynamic_route_contact_finger_groups):
            assert all(0 <= f < self.tactile_num_fingers for f in fingers), (
                f"dynamic_route_contact_fingers 第 {arm} 臂的 {fingers} 越界；"
                f"取值必须在 [0, {self.tactile_num_fingers})"
            )

    # ---- Convenience properties ----
    @property
    def tactile_total_fingers(self) -> int:
        """所有手臂的手指总数，也就是 dynamic 路由产生的 token 数（单臂 5，双臂 10）。"""
        return self.tactile_num_arms * self.tactile_num_fingers

    @property
    def tactile_dim_per_arm(self) -> int:
        """单条手臂的触觉维度（默认 20；去掉 proximity 后为 15）。"""
        return self.tactile_num_fingers * self.tactile_per_finger_dim

    @property
    def stage_state_indices(self) -> tuple[tuple[int, ...], ...]:
        """每条手臂的闭合信号 state 维度组，长度 = tactile_num_arms。

        单夹爪构型每组只有一个下标；多自由度末端执行器每组是该臂的若干维，
        模型取这些维在归一化空间的均值作为闭合信号。
        """
        return per_arm_index_groups(
            self.stage_state_index, self.tactile_num_arms, "stage_state_index", flat_is_per_arm=True
        )

    @property
    def dynamic_route_contact_finger_groups(self) -> tuple[tuple[int, ...], ...]:
        """每条手臂参与接触 RMS 的手指下标组，长度 = tactile_num_arms。"""
        return per_arm_index_groups(
            self.dynamic_route_contact_fingers,
            self.tactile_num_arms,
            "dynamic_route_contact_fingers",
            flat_is_per_arm=False,
        )

    @property
    def dynamic_route_contact_channel_indices(self) -> tuple[int, ...]:
        """参与接触 RMS 的指内通道：固定为三轴力。

        tactile_drop_proximity=True 时每指只剩 3 维，本来就全是力通道，取值不变。
        """
        return tuple(range(min(NUM_CONTACT_FORCE_CHANNELS, self.tactile_per_finger_dim)))

    @property
    def static_route_activation_thresholds(self) -> tuple[float, ...]:
        """每条手臂的 OPEN/PRE_CONTACT 阈值，长度 = tactile_num_arms。"""
        return broadcast_per_arm(
            self.static_route_activation_threshold,
            self.tactile_num_arms,
            "static_route_activation_threshold",
        )

    @property
    def dynamic_route_activation_thresholds(self) -> tuple[float, ...]:
        """每条手臂的 PRE_CONTACT/CONTACT 阈值，长度 = tactile_num_arms。"""
        return broadcast_per_arm(
            self.dynamic_route_activation_threshold,
            self.tactile_num_arms,
            "dynamic_route_activation_threshold",
        )

    @property
    def use_tactile(self) -> bool:
        """Whether tactile signals are enabled."""
        return self.tactile_mode != TactileMode.NONE

    @property
    def use_static_route(self) -> bool:
        """Whether instantaneous tactile evidence is injected into the VLM prompt."""
        return self.tactile_mode in (TactileMode.STATIC, TactileMode.DUAL)

    @property
    def use_dynamic_route(self) -> bool:
        """Whether tactile history is injected into the Action Expert."""
        return self.tactile_mode in (TactileMode.DYNAMIC, TactileMode.DUAL)

    @property
    def dynamic_has_history(self) -> bool:
        """Whether the dynamic route receives more than the current tactile frame."""
        return self.dynamic_history_len > 1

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
