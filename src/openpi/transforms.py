from collections.abc import Callable, Mapping, Sequence
import dataclasses
import re
from typing import Protocol, TypeAlias, TypeVar, runtime_checkable

import flax.traverse_util as traverse_util
import jax
import numpy as np
from openpi_client import image_tools

from openpi.models import tokenizer as _tokenizer
from openpi.policies import evt2_root_rot as _evt2_root_rot
from openpi.shared import array_typing as at
from openpi.shared import normalize as _normalize

DataDict: TypeAlias = at.PyTree
NormStats: TypeAlias = _normalize.NormStats


T = TypeVar("T")
S = TypeVar("S")


@runtime_checkable
class DataTransformFn(Protocol):
    def __call__(self, data: DataDict) -> DataDict:
        """Apply transformation to the data.

        Args:
            data: The data to apply the transform to. This is a possibly nested dictionary that contains
                unbatched data elements. Each leaf is expected to be a numpy array. Using JAX arrays is allowed
                but not recommended since it may result in extra GPU memory usage inside data loader worker
                processes.

        Returns:
            The transformed data. Could be the input `data` that was modified in place, or a new data structure.
        """


@dataclasses.dataclass(frozen=True)
class Group:
    """A group of transforms."""

    # Transforms that are applied to the model input data.
    inputs: Sequence[DataTransformFn] = ()

    # Transforms that are applied to the model output data.
    outputs: Sequence[DataTransformFn] = ()

    def push(self, *, inputs: Sequence[DataTransformFn] = (), outputs: Sequence[DataTransformFn] = ()) -> "Group":
        """Append transforms to the group and return a new group.

        Args:
            inputs: Appended to the *end* of the current input transforms.
            outputs: Appended to the *beginning* of the current output transforms.

        Returns:
            A new group with the appended transforms.
        """
        return Group(inputs=(*self.inputs, *inputs), outputs=(*outputs, *self.outputs))


@dataclasses.dataclass(frozen=True)
class CompositeTransform(DataTransformFn):
    """A composite transform that applies a sequence of transforms in order."""

    transforms: Sequence[DataTransformFn]

    def __call__(self, data: DataDict) -> DataDict:
        for transform in self.transforms:
            data = transform(data)
        return data


def compose(transforms: Sequence[DataTransformFn]) -> DataTransformFn:
    """Compose a sequence of transforms into a single transform."""
    return CompositeTransform(transforms)


@dataclasses.dataclass(frozen=True)
class RepackTransform(DataTransformFn):
    """Repacks an input dictionary into a new dictionary.

    Repacking is defined using a dictionary where the keys are the new keys and the values
    are the flattened paths to the old keys. We use '/' as the separator during flattening.

    Example:
    {
        "images": {
            "cam_high": "observation.images.top",
            "cam_low": "observation.images.bottom",
        },
        "state": "observation.state",
        "actions": "action",
    }
    """

    structure: at.PyTree[str]

    def __call__(self, data: DataDict) -> DataDict:
        flat_item = flatten_dict(data)
        return jax.tree.map(lambda k: flat_item[k], self.structure)


@dataclasses.dataclass(frozen=True)
class InjectDefaultPrompt(DataTransformFn):
    prompt: str | None

    def __call__(self, data: DataDict) -> DataDict:
        if self.prompt is not None and "prompt" not in data:
            data["prompt"] = np.asarray(self.prompt)
        return data


@dataclasses.dataclass(frozen=True)
class Normalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    # If true, will raise an error if any of the keys in the norm stats are not present in the data.
    strict: bool = False

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        return apply_tree(
            data,
            self.norm_stats,
            self._normalize_quantile if self.use_quantiles else self._normalize,
            strict=self.strict,
        )

    def _normalize(self, x, stats: NormStats):
        mean, std = stats.mean[..., : x.shape[-1]], stats.std[..., : x.shape[-1]]
        return (x - mean) / (std + 1e-6)

    def _normalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01[..., : x.shape[-1]], stats.q99[..., : x.shape[-1]]
        return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


@dataclasses.dataclass(frozen=True)
class Unnormalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        # Make sure that all the keys in the norm stats are present in the data.
        return apply_tree(
            data,
            self.norm_stats,
            self._unnormalize_quantile if self.use_quantiles else self._unnormalize,
            strict=False,
        )

    def _unnormalize(self, x, stats: NormStats):
        mean = pad_to_dim(stats.mean, x.shape[-1], axis=-1, value=0.0)
        std = pad_to_dim(stats.std, x.shape[-1], axis=-1, value=1.0)
        return x * (std + 1e-6) + mean

    def _unnormalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01, q99 = stats.q01, stats.q99
        if (dim := q01.shape[-1]) < x.shape[-1]:
            return np.concatenate([(x[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, x[..., dim:]], axis=-1)
        return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


@dataclasses.dataclass(frozen=True)
class ResizeImages(DataTransformFn):
    height: int
    width: int

    def __call__(self, data: DataDict) -> DataDict:
        data["image"] = {k: image_tools.resize_with_pad(v, self.height, self.width) for k, v in data["image"].items()}
        return data


@dataclasses.dataclass(frozen=True)
class SubsampleActions(DataTransformFn):
    stride: int

    def __call__(self, data: DataDict) -> DataDict:
        data["actions"] = data["actions"][:: self.stride]
        return data


@dataclasses.dataclass(frozen=True)
class DeltaActions(DataTransformFn):
    """Repacks absolute actions into delta action space."""

    # Boolean mask for the action dimensions to be repacked into delta action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
class AbsoluteActions(DataTransformFn):
    """Repacks delta actions into absolute action space."""

    # Boolean mask for the action dimensions to be repacked into absolute action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] += np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
class TokenizePrompt(DataTransformFn):
    tokenizer: _tokenizer.PaligemmaTokenizer
    discrete_state_input: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        tokens, token_masks = self.tokenizer.tokenize(prompt, state)
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": token_masks}


@dataclasses.dataclass(frozen=True)
class TokenizeFASTInputs(DataTransformFn):
    tokenizer: _tokenizer.FASTTokenizer

    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if not isinstance(prompt, str):
            prompt = prompt.item()

        state, actions = data["state"], data.get("actions")
        tokens, token_mask, ar_mask, loss_mask = self.tokenizer.tokenize(prompt, state, actions)
        return {
            **data,
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
            "token_ar_mask": ar_mask,
            "token_loss_mask": loss_mask,
        }


@dataclasses.dataclass(frozen=True)
class ExtractFASTActions(DataTransformFn):
    tokenizer: _tokenizer.FASTTokenizer
    action_horizon: int
    action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data:
            return data
        # Model outputs are saved in "actions", but for FAST models they represent tokens.
        tokens = data.pop("actions")
        actions = self.tokenizer.extract_actions(tokens.astype(np.int32), self.action_horizon, self.action_dim)
        return {
            **data,
            "actions": actions,
        }


@dataclasses.dataclass(frozen=True)
class PromptFromLeRobotTask(DataTransformFn):
    """Extracts a prompt from the current LeRobot dataset task."""

    # Contains the LeRobot dataset tasks (dataset.meta.tasks).
    tasks: dict[int, str]

    def __call__(self, data: DataDict) -> DataDict:
        if "task_index" not in data:
            raise ValueError('Cannot extract prompt without "task_index"')

        task_index = int(data["task_index"])
        if (prompt := self.tasks.get(task_index)) is None:
            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks}")

        return {**data, "prompt": prompt}


@dataclasses.dataclass(frozen=True)
class PadStatesAndActions(DataTransformFn):
    """Zero-pads states and actions to the model action dimension."""

    model_action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        data["state"] = pad_to_dim(data["state"], self.model_action_dim, axis=-1)
        if "actions" in data:
            data["actions"] = pad_to_dim(data["actions"], self.model_action_dim, axis=-1)
        return data

@dataclasses.dataclass(frozen=True)
class SelectTactileChannels(DataTransformFn):
    """Keep a subset of the raw tactile vector.

    Dataset order is arm-major and finger-major, with Fx, Fy, Fz, proximity
    inside each finger. ``indices`` lists the positions that remain, in the
    order the model expects. This runs before Normalize.
    """

    indices: tuple[int, ...]
    raw_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        if "tactile" not in data:
            return data
        tac = np.asarray(data["tactile"], dtype=np.float32)
        if tac.shape[-1] == len(self.indices):
            return data
        if tac.shape[-1] != self.raw_dim:
            raise ValueError(
                f"SelectTactileChannels: expected last dimension {self.raw_dim} or "
                f"{len(self.indices)}, got {tac.shape[-1]}"
            )
        data["tactile"] = tac[..., list(self.indices)]
        return data


@dataclasses.dataclass(frozen=True)
class ZeroTactileForces(DataTransformFn):
    """Supply a fixed raw-zero force history before Normalize.

    Used by the zero-force control experiment in both training and serving.
    Keep the configured history and channel shape even if the client omits
    tactile input, so the model still receives all tactile tokens. Raw zero
    generally becomes a nonzero constant after baseline normalization.
    """

    history_len: int
    tactile_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        data["tactile"] = np.zeros((self.history_len, self.tactile_dim), dtype=np.float32)
        return data


@dataclasses.dataclass(frozen=True)
class DropTactileProximity(DataTransformFn):
    """Drop the last dimension (proximity) for each finger.

    The input tactile layout is assumed to be finger-major, matching
    ``pi0._reshape_to_per_finger``:
        [..., A * F * raw_per_finger_dim]
        = [F0_Fx, F0_Fy, F0_Fz, F0_prox, F1_Fx, ..., F_last_prox]
    Output:
        [..., A * F * (raw_per_finger_dim - 1)]
        = [F0_Fx, F0_Fy, F0_Fz, F1_Fx, ..., F_last_Fz]

    双臂（num_arms=2）时输入按臂优先拼接，即 [臂0 的 F*4 维, 臂1 的 F*4 维]。
    由于每根手指的 proximity 都在自己那 4 维的末位，裁剪逻辑与臂数无关，
    num_arms 只用于计算总手指数和校验输入维度。

    This must run before Normalize / SelectDynamicTactileHistory so that the
    normalization statistics are computed from the reduced data.
    """
    num_arms: int = 1             # 手臂数：1 = 单臂，2 = 双臂
    num_fingers: int = 5          # 每条手臂的手指数（不是总数）
    raw_per_finger_dim: int = 4   # Original per-finger dataset dimension, including proximity.

    def __call__(self, data: DataDict) -> DataDict:
        if "tactile" not in data:
            return data
        tac = np.asarray(data["tactile"], dtype=np.float32)
        total_fingers = self.num_arms * self.num_fingers
        expected = total_fingers * self.raw_per_finger_dim
        if tac.shape[-1] != expected:
            raise ValueError(
                f"DropTactileProximity: expected last dimension = {expected} "
                f"(num_arms={self.num_arms} * num_fingers={self.num_fingers} "
                f"* raw_per_finger_dim={self.raw_per_finger_dim}), got {tac.shape[-1]}"
            )
        leading = tac.shape[:-1]
        # [..., A*F*4] -> [..., A*F, 4] -> drop last dimension -> [..., A*F, 3] -> [..., A*F*3]
        tac = tac.reshape(*leading, total_fingers, self.raw_per_finger_dim)[..., :-1]
        out_dim = total_fingers * (self.raw_per_finger_dim - 1)
        data["tactile"] = tac.reshape(*leading, out_dim)
        return data


@dataclasses.dataclass(frozen=True)
class Evt2HeadingCanonicalize(DataTransformFn):
    """Remove episode-init yaw from state and action root 6D (dataset-side).

    EVT2 全身 47 维里最后 6 维是 root 姿态的 rot6d 表示。state 来自 IMU 坐标系、
    action 来自 master/GMR 坐标系，两者主要差一个「每条 episode 近似恒定的 yaw 偏移」
    （倾角只差约 1 度）。绝对 yaw 在跨 episode 时占据了大部分差异；各自扣掉本条 episode
    的初始 yaw 之后，state 与 action 能对齐到约 3 度。

    因此这里对两条流分别做朝向规范化：各自左乘 Rz(-该流的初始 yaw)。roll/pitch 不动
    （相对重力是绝对量），只消掉「机器人一开始朝哪个方向」这个与任务无关的自由度。

    必须在 Normalize 之前执行 —— 它改的是原始物理量，归一化统计量要按规范化之后的分布算，
    所以启用或改动本变换后必须重算 norm stats。
    需要样本里带 episode_index：RepackTransform 会丢弃未映射的键，记得在 repack 里保留它。
    初始 yaw 表为空时整个变换是 no-op，方便在表还没生成时先把管线跑通。
    """

    # 每条 episode 的初始 yaw（弧度），下标即 episode_index。
    init_yaw_state: Sequence[float] = ()
    init_yaw_action: Sequence[float] = ()
    root_start: int = 41
    root_stop: int = 47

    def __call__(self, data: DataDict) -> DataDict:
        if not self.init_yaw_state or not self.init_yaw_action:
            return data
        if "episode_index" not in data:
            return data

        ep = int(np.asarray(data["episode_index"]).reshape(-1)[0])
        if ep < 0 or ep >= len(self.init_yaw_state) or ep >= len(self.init_yaw_action):
            raise IndexError(
                f"episode_index={ep} 超出朝向初始 yaw 表的范围 "
                f"(state={len(self.init_yaw_state)}, action={len(self.init_yaw_action)})"
            )
        yaw_s = float(self.init_yaw_state[ep])
        yaw_a = float(self.init_yaw_action[ep])
        root_slice = slice(self.root_start, self.root_stop)

        if (state := data.get("state")) is not None:
            state = np.asarray(state, dtype=np.float32)
            root = _evt2_root_rot.remove_yaw_rot6d(state[..., root_slice], yaw_s)
            data["state"] = _evt2_root_rot.set_root_rot6d(state, root, root_slice)

        if (actions := data.get("actions")) is not None:
            actions = np.asarray(actions, dtype=np.float32)
            root = _evt2_root_rot.remove_yaw_rot6d(actions[..., root_slice], yaw_a)
            data["actions"] = _evt2_root_rot.set_root_rot6d(actions, root, root_slice)

        # 把 yaw 存下来，推理侧可以据此把预测动作转回世界坐标系。
        data["heading_yaw_state"] = np.asarray(yaw_s, dtype=np.float32)
        data["heading_yaw_action"] = np.asarray(yaw_a, dtype=np.float32)
        data["heading_canonicalized"] = np.True_
        return data


@dataclasses.dataclass(frozen=True)
class SelectDynamicTactileHistory(DataTransformFn):
    """Split normalized tactile frames into causal history and future training targets.

    The loader provides causal history followed by K configured future samples.
    Only the first H samples remain in tactile and can condition actions. The
    final K frames are stored separately for the auxiliary training objective.
    """
    dynamic_history_len: int = 1
    future_horizon: int = 0
    # Force-flow policies accept history alone at inference; compute_loss still
    # requires separate future targets during training.
    allow_history_only: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        if "tactile" not in data:
            return data

        tactile = data["tactile"]

        # Inference mode: only the current frame [D], so no split is needed.
        if np.ndim(tactile) < 2:
            return data

        # Training mode.
        h = self.dynamic_history_len
        required = h + self.future_horizon
        if self.allow_history_only and tactile.shape[0] == h:
            data["tactile"] = tactile[0] if h == 1 else tactile
            return data
        if tactile.shape[0] < required:
            raise ValueError(
                f"Expected at least {required} tactile frames "
                f"(history={h}, future={self.future_horizon}), got {tactile.shape[0]}"
            )

        data["tactile"] = tactile[:h]
        if self.future_horizon > 0:
            data["future_tactile"] = tactile[h:required]
            if self.allow_history_only:
                padding = np.asarray(data.pop("tactile_is_pad", np.zeros(tactile.shape[0], dtype=bool)))
                if padding.shape != (tactile.shape[0],):
                    raise ValueError("Tactile padding mask must match the queried tactile sequence")
                data["future_tactile_mask"] = ~padding[h:required]

        # Remove the history dimension when the history length is one.
        if h == 1:
            data["tactile"] = data["tactile"][0]

        return data

def flatten_dict(tree: at.PyTree) -> dict:
    """Flatten a nested dictionary. Uses '/' as the separator."""
    return traverse_util.flatten_dict(tree, sep="/")


def unflatten_dict(tree: dict) -> at.PyTree:
    """Unflatten a flattened dictionary. Assumes that '/' was used as a separator."""
    return traverse_util.unflatten_dict(tree, sep="/")


def transform_dict(patterns: Mapping[str, str | None], tree: at.PyTree) -> at.PyTree:
    """Transform the structure of a nested dictionary using a set of patterns.

    The transformation is defined using the `patterns` dictionary. The keys are the
    input keys that should be matched and the values are the new names inside the output
    dictionary. If the value is None, the input key is removed.

    Both keys and values should represent flattened paths using '/' as the separator.
    Keys can be regular expressions and values can include backreferences to the
    matched groups (see `re.sub` for more details). Note that the regular expression
    must match the entire key.

    The order inside the `patterns` dictionary is important. Only the first pattern that
    matches the input key will be used.

    See unit tests for more examples.

    Args:
        patterns: A mapping from old keys to new keys.
        tree: The nested dictionary to transform.

    Returns:
        The transformed nested dictionary.
    """
    data = flatten_dict(tree)

    # Compile the patterns.
    compiled = {re.compile(k): v for k, v in patterns.items()}

    output = {}
    for k in data:
        for pattern, repl in compiled.items():
            if pattern.fullmatch(k):
                new_k = pattern.sub(repl, k, count=1) if repl is not None else None
                break
        else:
            # Use the original key if no match is found.
            new_k = k

        if new_k is not None:
            if new_k in output:
                raise ValueError(f"Key '{new_k}' already exists in output")
            output[new_k] = data[k]

    # Validate the output structure to make sure that it can be unflattened.
    names = sorted(output)
    for i in range(len(names) - 1):
        name, next_name = names[i : i + 2]
        if next_name.startswith(name + "/"):
            raise ValueError(f"Leaf '{name}' aliases a node of '{next_name}'")

    return unflatten_dict(output)


def apply_tree(
    tree: at.PyTree[T], selector: at.PyTree[S], fn: Callable[[T, S], T], *, strict: bool = False
) -> at.PyTree[T]:
    tree = flatten_dict(tree)
    selector = flatten_dict(selector)

    def transform(k: str, v: T) -> T:
        if k in selector:
            return fn(v, selector[k])
        return v

    if strict:
        for k in selector:
            if k not in tree:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree.items()})


def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1, value: float = 0.0) -> np.ndarray:
    """Pad an array to the target dimension with zeros along the specified axis."""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width, constant_values=value)
    return x


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """Make a boolean mask for the given dimensions.

    Example:
        make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
        make_bool_mask(2, 0, 2) == (True, True, True, True)

    Args:
        dims: The dimensions to make the mask for.

    Returns:
        A tuple of booleans.
    """
    result = []
    for dim in dims:
        if dim > 0:
            result.extend([True] * (dim))
        else:
            result.extend([False] * (-dim))
    return tuple(result)


def _assert_quantile_stats(norm_stats: at.PyTree[NormStats]) -> None:
    for k, v in flatten_dict(norm_stats).items():
        if v.q01 is None or v.q99 is None:
            raise ValueError(
                f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
            )
