"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import os
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.duotac_vla_config as duotac_vla_config
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.libero_policy as libero_policy
import openpi.policies.duotac_policy_1_camera as duotac_policy_1_camera
import openpi.policies.evt2_root_rot as evt2_root_rot
import openpi.policies.duotac_policy_3_camera as duotac_policy_3_camera
from openpi.models.duotac_vla_config import TactileMode
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.misc.polaris_config as polaris_config
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter

_DATASET_NAMESPACE = os.environ.get("DUOTAC_DATASET_NAMESPACE", "anonymous")
_DEFAULT_PROJECT_NAME = os.environ.get("DUOTAC_PROJECT_NAME", "duotac-vla")
# EVT2 全身操作数据集所在的命名空间（数据集根目录下的一级目录名）。
_EVT2_NAMESPACE = os.environ.get("DUOTAC_EVT2_NAMESPACE", "evt2")


def _private_dataset(name: str, namespace: str = _DATASET_NAMESPACE) -> str:
    """Build a dataset ID without embedding a private account or organization name.

    repo_id 会被 LeRobot 解析成 <数据集根目录>/<namespace>/<name>，所以
    /home/ps/dataset/evt2/Pick 对应 _private_dataset("Pick", namespace=_EVT2_NAMESPACE)。
    namespace 默认取 DUOTAC_DATASET_NAMESPACE，按数据集覆盖时显式传入。
    """
    return f"{namespace}/{name}"


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("action",)

    dynamic_history_len: int = 0

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = ()


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


# 模型 action_dim 的默认值 32 是给 7+1 类构型留的 padding 上限：机器人真实动作维度比它小，
# 训练时补零到 32，推理输出时再切回真实维度。
_PADDED_ACTION_DIM = 32


# EVT2 全身构型的动作维度：29 关节 + 6 左手末端执行器 + 6 右手末端执行器 + 6 root rot6d。
# 只有这个构型的 state/action 末尾带 root 姿态，因而需要朝向规范化。
_EVT2_ACTION_DIM = 47
_HEADING_INIT_YAW_FILENAME = "heading_init_yaw.json"


def _heading_canonicalize_transform(
    assets_dirs: pathlib.Path,
    repo_id: str | None,
    robot_action_dim: int,
    enabled: bool | None,
) -> _transforms.Evt2HeadingCanonicalize | None:
    """按需构造朝向规范化变换；不适用或缺表时返回 None。

    enabled=None 表示自动判断：动作维度等于 EVT2 全身的 47 维时启用。
    初始 yaw 表与 norm_stats.json 同目录（assets_dirs/repo_id/heading_init_yaw.json），
    由 scripts/compute_evt2_heading_init_yaw.py 生成。
    """
    if enabled is None:
        enabled = robot_action_dim == _EVT2_ACTION_DIM
    if not enabled:
        return None

    if robot_action_dim != _EVT2_ACTION_DIM:
        raise ValueError(
            f"heading_canonicalize 需要 EVT2 的 {_EVT2_ACTION_DIM} 维构型（root 姿态在 [41:47]），"
            f"当前真实动作维度为 {robot_action_dim}"
        )

    path = assets_dirs / (repo_id or "") / _HEADING_INIT_YAW_FILENAME
    if not path.exists():
        logging.warning(
            "未找到朝向初始 yaw 表 %s，跳过朝向规范化。"
            "先运行 scripts/compute_evt2_heading_init_yaw.py 生成它，然后重算 norm stats。",
            path,
        )
        return None

    init_yaw_state, init_yaw_action = evt2_root_rot.load_heading_init_yaw(path)
    return _transforms.Evt2HeadingCanonicalize(
        init_yaw_state=init_yaw_state,
        init_yaw_action=init_yaw_action,
    )


def _robot_action_dim(model_config: _model.BaseModelConfig, action_dim_per_arm: int, num_arms: int) -> int:
    """推断机器人的真实动作维度，用于裁剪输出动作和生成 delta mask。

    默认按构型推算（每臂 action_dim_per_arm 维 × 臂数，单臂 8、双臂 16）。
    但当 action_dim 被显式设成大于 32 时，说明机器人本身的动作维度就有这么大
    （例如 EVT2 全身 47 维），根本没有 padding 可切，此时直接输出全部 action_dim 维。
    """
    if model_config.action_dim > _PADDED_ACTION_DIM:
        return model_config.action_dim
    return action_dim_per_arm * num_arms


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(
                                model_config.max_token_len,
                                tactile_num_arms=model_config.tactile_num_arms,
                                tactile_num_fingers=model_config.tactile_num_fingers,
                                tactile_per_finger_dim=model_config.tactile_per_finger_dim,
                                stage_aware_gating_enabled=model_config.stage_aware_gating_enabled,
                                stage_state_index=model_config.stage_state_index,
                                static_route_activation_threshold=model_config.static_route_activation_threshold,
                            ),
                            discrete_state_input=model_config.discrete_state_input,
                            use_static_tactile_route=model_config.use_static_route,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.

    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = (
        droid_rlds_dataset.RLDSDataset(
            name="droid",
            version="1.0.1",
            weight=1.0,
            filter_dict_path="gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json",
        ),
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            datasets=self.datasets,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )

@dataclasses.dataclass(frozen=True)
class LeRobotDuoTacDataConfig1Camera(DataConfigFactory):
    """LeRobot data pipeline for single-camera DuoTac-VLA training."""
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # 单条手臂的动作维度（默认 7 关节 + 1 夹爪）。真实动作维度 = 该值 × 模型配置的臂数，
    # 用于裁剪输出动作和生成 delta mask。非 7+1 构型在这里改。
    action_dim_per_arm: int = 8
    # delta mask 的 make_bool_mask 参数：正数段取增量、负数段保持绝对值。
    # None 表示按 7+1 构型推算（每臂前 7 维关节取增量、夹爪维绝对），双臂即 (7, -1, 7, -1)。
    # 其它构型必须显式给出，例如 EVT2 全身 47 维用 (29, -18)。展开后的长度必须等于真实动作维度。
    delta_action_mask_dims: tuple[int, ...] | None = None
    # 是否对 root 姿态做朝向规范化（扣掉每条 episode 的初始 yaw）。
    # None = 自动：真实动作维度等于 EVT2 全身构型的 47 维时启用，其它构型（没有 root 姿态维）不启用。
    # 需要 assets 目录下有 heading_init_yaw.json，缺失时会告警并跳过。
    heading_canonicalize: bool | None = None

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "tactile": "observation.tactile",
                        "actions": "action",
                    }
                )
            ]
        )
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # 臂数决定真实动作维度和 delta mask 的重复次数：单臂 8 维，双臂 16 维。
        num_arms = getattr(model_config, "tactile_num_arms", 1)
        robot_action_dim = _robot_action_dim(model_config, self.action_dim_per_arm, num_arms)

        duotac_inputs: list[_transforms.DataTransformFn] = []
        # 朝向规范化必须排在最前：DuoTacInputs 会重建 dict、丢掉 episode_index，而查初始 yaw 要用它。
        # 位置上它也必须在 Normalize 之前（改的是原始物理量），在 DeltaActions 之前则无所谓 ——
        # root 姿态那 6 维不在 delta mask 里，两者互不干扰。
        if heading := _heading_canonicalize_transform(
            assets_dirs, self.repo_id, robot_action_dim, self.heading_canonicalize
        ):
            duotac_inputs.append(heading)
        duotac_inputs.append(duotac_policy_1_camera.DuoTacInputs(model_type=model_config.model_type))
        # Pi0Config.tactile_drop_proximity alone controls proximity removal. Recompute norm stats after changes.
        if getattr(model_config, "tactile_drop_proximity", False):
            duotac_inputs.append(
                _transforms.DropTactileProximity(
                    num_arms=num_arms,
                    num_fingers=getattr(model_config, "tactile_num_fingers", 5),
                    raw_per_finger_dim=4,
                )
            )
        data_transforms = _transforms.Group(
            inputs=duotac_inputs,
            outputs=[duotac_policy_1_camera.DuoTacOutputs(action_dim=robot_action_dim)],
        )

        # 每条臂前 7 维（关节）取 delta，夹爪维保持绝对值；双臂即 (7, -1, 7, -1)。
        delta_dims = self.delta_action_mask_dims
        if delta_dims is None:
            delta_dims = (self.action_dim_per_arm - 1, -1) * num_arms
        delta_action_mask = _transforms.make_bool_mask(*delta_dims)
        # DeltaActions 只作用于 mask 覆盖的前 N 维，长度对不上会静默漏掉后面的维度
        # （47 维动作配 16 维 mask 时，dim 16-46 会全部保持绝对值而不报错）。
        if len(delta_action_mask) != robot_action_dim:
            raise ValueError(
                f"delta mask 展开后长度 {len(delta_action_mask)} != 真实动作维度 {robot_action_dim}；"
                f"请设置 delta_action_mask_dims"
            )
        data_transforms = data_transforms.push(
            inputs=[_transforms.DeltaActions(delta_action_mask)],
            outputs=[_transforms.AbsoluteActions(delta_action_mask)],
        )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        # Add tactile sequence splitting after Normalize.
        base = self.base_config or DataConfig()
        model_transforms = model_transforms.push(
            inputs=[
                _transforms.SelectDynamicTactileHistory(
                    dynamic_history_len=max(base.dynamic_history_len, 1),
                )
            ],
        )

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )

@dataclasses.dataclass(frozen=True)
class LeRobotDuoTacDataConfig3Camera(DataConfigFactory):
    """LeRobot data pipeline for three-camera DuoTac-VLA training."""
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # 单条手臂的动作维度（默认 7 关节 + 1 夹爪）。真实动作维度 = 该值 × 模型配置的臂数。
    action_dim_per_arm: int = 8

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "tactile": "observation.tactile",
                        "force": "observation.force",
                        "actions": "action",
                    }
                )
            ]
        )
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        num_arms = getattr(model_config, "tactile_num_arms", 1)
        robot_action_dim = _robot_action_dim(model_config, self.action_dim_per_arm, num_arms)

        duotac_inputs: list[_transforms.DataTransformFn] = [
            duotac_policy_3_camera.DuoTacInputs(model_type=model_config.model_type),
        ]
        # Pi0Config.tactile_drop_proximity alone controls proximity removal. Recompute norm stats after changes.
        if getattr(model_config, "tactile_drop_proximity", False):
            duotac_inputs.append(
                _transforms.DropTactileProximity(
                    num_arms=num_arms,
                    num_fingers=getattr(model_config, "tactile_num_fingers", 5),
                    raw_per_finger_dim=4,
                )
            )
        data_transforms = _transforms.Group(
            inputs=duotac_inputs,
            outputs=[duotac_policy_3_camera.DuoTacOutputs(action_dim=robot_action_dim)],
        )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )

@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = _DEFAULT_PROJECT_NAME
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 5000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


# ===== Stage-aware gate calibration for four target datasets (all frames, 2026-07-19) =====
# All values use the training q01-q99 quantile-normalized space (Normalize._normalize_quantile:
# (x - q01) / (q99 - q01 + 1e-6) * 2 - 1, identical for state and tactile):
#   static_route_activation_threshold -- OPEN/PRE_CONTACT boundary in normalized gripper state;
#   dynamic_route_contact_baseline -- per-dimension tactile median over OPEN-stage frames
#       (the full 20-dimensional no-contact rest value). Normalization maps dimensions resting
#       near q01 to -1, but rest points differ by dimension, so subtracting the baseline is
#       necessary to measure contact. Raw proximity rest is nonzero, so it must be measured;
#   dynamic_route_activation_threshold -- PRE_CONTACT/CONTACT boundary over the primary three fingers
#       (thumb/index/middle, dynamic_route_contact_fingers=(0, 1, 2)). The model compares it with the peak
#       per-frame RMS over history. Select it in the gap between the OPEN-stage noise range
#       (p95-p99) and the main CONTACT-stage distribution. Gate switches were also verified
#       per episode (p90 <= 8, without chatter).
# Recalibrate these values after recomputing normalization statistics.
_SHAKE_3_BOTTLES_STAGE_AWARE_GATE = dict(
    static_route_activation_threshold=0.015,
    # Closed frames are almost always in contact while shaking: all-frame valley=0.50 (sig 0.95), insensitive in 0.4-0.6.
    dynamic_route_activation_threshold=0.50,
    dynamic_route_contact_baseline=(
        -0.995, -0.322, -1.0, -1.0, 0.888, -0.543, -1.0, -1.0, 0.936, 0.176,
        -1.0, -1.0, 0.201, -0.041, -1.0, -1.0, -0.759, -0.24, -1.0, -1.0,
    ),
)
_BLIND_GRASPING_STAGE_AWARE_GATE = dict(
    static_route_activation_threshold=-0.065,
    # Open noise on three fingers is very low (p95=0.015); the no-contact/contact gap is wide and insensitive in 0.1-0.3.
    dynamic_route_activation_threshold=0.15,
    dynamic_route_contact_baseline=(
        -0.997, 0.806, -1.0, -1.0, -0.999, -0.221, -1.0, -1.0, 1.001, -0.916,
        -1.0, -1.0, 1.001, -0.73, -1.0, -1.0, 0.403, -0.016, -0.814, -1.0,
    ),
)
_GRASP_EGG_STAGE_AWARE_GATE = dict(
    static_route_activation_threshold=-0.73,
    # Egg contact force is low: place the threshold just above the open-noise upper range (p99=0.104).
    # With window-peak measurement, 0.105 vs 0.12 gives 80.2% vs 75.1% contact recall and 0.24% false positives for both.
    dynamic_route_activation_threshold=0.105,
    dynamic_route_contact_baseline=(
        -0.867, 0.896, -1.0, -1.0, -0.997, 0.906, -1.0, -1.0, 0.888, 0.26,
        -1.0, -1.0, 0.944, 0.262, -1.0, -1.0, 0.666, -0.497, -1.0, -0.08,
    ),
)
_UNPLUGGING_STAGE_AWARE_GATE = dict(
    static_route_activation_threshold=-0.687,
    # Open p99=0.304 and the main contact distribution is >0.39; use 0.25 (1.5% open false positives).
    dynamic_route_activation_threshold=0.25,
    dynamic_route_contact_baseline=(
        -0.764, 0.749, -1.0, -1.0, -0.684, 0.543, -1.0, -0.972, 0.262, 0.731,
        -1.0, -1.0, 0.334, 0.933, -1.0, -1.0, 0.341, -0.186, -1.0, -1.0,
    ),
)

# ===== wbc_pick（EVT2 双臂全身）的门控参数 =====
# 在 evt2/Pick 全部 221 个 episode / 80517 帧上离线标定（2026-08-21），归一化空间与训练一致
# （assets/wbc_pick/evt2/Pick/norm_stats.json 的 q01-q99，且 state 已做朝向规范化）。
# 上面四组单臂参数与任务、传感器批次、归一化统计量强相关，既不能挪用到本任务，
# 两条臂之间也不能互相镜像，所以逐臂独立标定。
#
# 与单夹爪构型的三点差别：
#   1) EVT2 没有单一的夹爪开合标量。闭合信号取每手末端执行器全部 6 维的均值
#      （state[29:35] / state[35:41]），不做人为挑选。闭合直方图的谷显著度为 0.52 / 0.83；
#      按双峰清晰度筛子集（如只取 EE 内序号 3、4）能到 0.82 / 0.95，但 OPEN 阶段占比几乎
#      不变（30.9%/53.0% vs 30.9%/52.6%），DYNAMIC 路由更是完全不受影响（它不看闭合信号），
#      不值得为此引入一个只在本数据集上验证过的维度选择。
#   2) 右手 0 号手指的触觉（tactile dim 20-23）全程恒为零 —— 传感器损坏或未接入，
#      因此右臂的接触判据跳过它，改用手指 (1, 2, 3)。修好传感器重采后需要重标。
#   3) 两条路由的判据互相独立：STATIC 只看闭合信号，DYNAMIC 只看触觉 RMS。
#      DYNAMIC 不再串联「已闭合」这一条件 —— 实测它对精确率零贡献（99.3% vs 99.4%），
#      却让召回从 95.9% 掉到 72.8%（臂0）、99.5% 掉到 59.1%（臂1）。代价是两条路由的
#      开关不互相嵌套：接触帧的闭合信号一直延伸到归一化下界 -1，所以存在 DYNAMIC 已打开
#      而 STATIC 仍关闭的帧（臂0 约 11%、臂1 约 28%）。
#
# STATIC 阈值取闭合信号直方图的自然谷底（它定义 OPEN/PRE_CONTACT 边界，本就该在接触之前
# 触发，不该用接触指标去优化）；DYNAMIC 阈值以物理接触（该臂参与手指三轴力绝对值之和 > 1.0）
# 为真值最大化 F1。155/66 的 episode 留出集验证：
#   臂0  DYNAMIC 验证 精确率  97.3%  召回 99.3%  F1 98.3%   门控切换/episode p50=1 p90=3
#   臂1  DYNAMIC 验证 精确率 100.0%  召回 92.1%  F1 95.9%   门控切换/episode p50=1 p90=5
#   STATIC 的 OPEN 阶段占比：臂0 30.9%、臂1 52.6%
# 重算归一化统计量后需要重新标定。
_WBC_PICK_STAGE_AWARE_GATE = dict(
    stage_aware_gating_enabled=True,
    stage_state_index=((29, 30, 31, 32, 33, 34), (35, 36, 37, 38, 39, 40)),
    dynamic_route_contact_fingers=((0, 1, 2), (1, 2, 3)),
    static_route_activation_threshold=(-0.517, 0.025),
    dynamic_route_activation_threshold=(0.08, 0.08),
    # 每臂 20 维、按臂优先拼接；OPEN 阶段各维中位数。右手 0 号手指四维恒为 -1 即传感器失效。
    dynamic_route_contact_baseline=(
        0.918, -0.593, -1, -1, -0.688, -0.055, -1, -1, -0.655, 0.419,
        -1, -1, -0.038, 0.266, -1, -1, -0.751, 0.766, -1, -1,
        -1, -1, -1, -1, 0.69, -0.053, -1, -1, 0.782, 0.389,
        -1, -1, 0.669, 0.609, -1, -1, 0.757, 0.572, -1, -1,
    ),
)


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    #
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instructions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi0-FAST-base on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi0_fast_full_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/path/to/rlds_data",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    # ============================================= Find the water-filled bottle among three =============================================
    # ---- Stage-aware gate calibration in normalized space (all dataset frames, 2026-07-19) ----
    #   static_route_activation_threshold -- OPEN/PRE_CONTACT boundary from gripper state;
    #   dynamic_route_contact_baseline -- per-dimension tactile median over OPEN-stage frames;
    #   dynamic_route_activation_threshold -- PRE_CONTACT/CONTACT boundary from tactile RMS.
    # Shake_3_Bottles closed frames are almost always in contact while shaking, so use the
    # all-frame valley ~= 0.45 (between open p95=0.25 and closed p10=0.73), not a closed-frame valley.
    TrainConfig(
        name="duotac_vla_shake_3_bottles",
        project_name="duotac-vla",
        model=duotac_vla_config.DuoTacVLAConfig(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            tactile_mode=TactileMode.DUAL,
            tactile_dim=20,
            dynamic_history_len=30,
            **_SHAKE_3_BOTTLES_STAGE_AWARE_GATE,
        ),
        data=LeRobotDuoTacDataConfig1Camera(
            repo_id=_private_dataset("Shake_3_Bottles"),
            default_prompt="Shake bottles to check water. Put empty bottles back. Put the water bottle on the scale.",
            base_config=DataConfig(
                dynamic_history_len=30,
            ),
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "camera_top": "observation.images.camera_top",
                            },
                            "state": "observation.state",
                            "tactile": "observation.tactile",
                            "actions": "action",
                        }
                    ),
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_workers=8,
        batch_size=32,
        num_train_steps=20_000,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
    ),
    # ============================================= Blindly grasp a tennis ball from a cabinet =============================================
    TrainConfig(
        name="duotac_vla_blind_grasping",
        project_name="duotac-vla",
        model=duotac_vla_config.DuoTacVLAConfig(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            tactile_mode=TactileMode.DUAL,
            tactile_dim=20,
            dynamic_history_len=30,
            **_BLIND_GRASPING_STAGE_AWARE_GATE,
        ),
        data=LeRobotDuoTacDataConfig1Camera(
            repo_id=_private_dataset("Blind_Grasping"),
            default_prompt="Pick up the tennis ball from the cabinet and place it into the basket.",
            base_config=DataConfig(
                dynamic_history_len=30,
            ),
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "camera_top": "observation.images.camera_top",
                            },
                            "state": "observation.state",
                            "tactile": "observation.tactile",
                            "actions": "action",
                        }
                    ),
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_workers=8,
        batch_size=32,
        num_train_steps=20_000,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
    ),

    # ============================================= Grasp an egg =============================================
    TrainConfig(
        name="duotac_vla_grasp_egg",
        project_name="duotac-vla",
        model=duotac_vla_config.DuoTacVLAConfig(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            tactile_mode=TactileMode.DUAL,
            tactile_dim=20,
            dynamic_history_len=30,
            **_GRASP_EGG_STAGE_AWARE_GATE,
        ),
        data=LeRobotDuoTacDataConfig1Camera(
            repo_id=_private_dataset("Grasp_Egg"),
            default_prompt="Pick up the egg from the plate and place it into the small box.",
            base_config=DataConfig(
                dynamic_history_len=30,
            ),
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "camera_top": "observation.images.camera_top",
                            },
                            "state": "observation.state",
                            "tactile": "observation.tactile",
                            "actions": "action",
                        }
                    ),
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_workers=8,
        batch_size=32,
        num_train_steps=20_000,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
    ),

    # ============================================= Unplug a plug =============================================
    TrainConfig(
        name="duotac_vla_unplugging",
        project_name="duotac-vla",
        model=duotac_vla_config.DuoTacVLAConfig(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            tactile_mode=TactileMode.DUAL,
            tactile_dim=20,
            dynamic_history_len=30,
            **_UNPLUGGING_STAGE_AWARE_GATE,
        ),
        data=LeRobotDuoTacDataConfig1Camera(
            repo_id=_private_dataset("Unplugging"),
            default_prompt="Unplug the plug and put it on the plate.",
            base_config=DataConfig(
                dynamic_history_len=30,
            ),
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "camera_top": "observation.images.camera_top",
                            },
                            "state": "observation.state",
                            "tactile": "observation.tactile",
                            "actions": "action",
                        }
                    ),
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_workers=8,
        batch_size=32,
        num_train_steps=20_000,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
    ),

    # ============================================= WBC =============================================
    TrainConfig(
        name="wbc_pick",
        project_name="WBC",
        model=duotac_vla_config.DuoTacVLAConfig(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            tactile_mode=TactileMode.DUAL,
            # EVT2 全身构型：state / action 都是 47 维，本身就大于默认的 32，
            # 不存在 padding，_robot_action_dim 会让输出保留全部 47 维。
            action_dim=47,
            # 双臂：每臂 5 指 × 4 维 = 20 维，按臂优先拼接成 40 维。
            tactile_num_arms=2,
            tactile_dim=40,
            # prompt 要写 47 维 state + 40 维触觉的离散 bin，实测最长 345 token，
            # 超过 pi05 默认的 200 会把触觉段整段截掉。384 留出约 39 token 余量。
            # 单臂 8 维 state + 20 维触觉最长约 135 token，沿用默认 200 即可。
            max_token_len=384,
            dynamic_history_len=30,
            **_WBC_PICK_STAGE_AWARE_GATE,
        ),
        data=LeRobotDuoTacDataConfig1Camera(
            # /home/ps/dataset/evt2/Pick
            repo_id=_private_dataset("Pick", namespace=_EVT2_NAMESPACE),
            default_prompt="perform the whole-body manipulation task",
            # EVT2 全身 47 维布局（见 convert_evt2_data_to_lerobot.py）：
            #   [0:29]  master29 关节角        -> 取增量
            #   [29:35] 左手末端执行器 6 维    -> 绝对值（0-1000 计数，比照夹爪处理）
            #   [35:41] 右手末端执行器 6 维    -> 绝对值
            #   [41:47] root 姿态 rot6d        -> 绝对值（对旋转表示的分量做差没有几何意义）
            delta_action_mask_dims=(29, -18),
            base_config=DataConfig(
                dynamic_history_len=30,
            ),
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "camera_top": "observation.images.camera_top",
                            },
                            "state": "observation.state",
                            "tactile": "observation.tactile",
                            "actions": "action",
                            # 朝向规范化要按 episode 查初始 yaw；RepackTransform 会丢弃未映射的键。
                            "episode_index": "episode_index",
                        }
                    ),
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_workers=8,
        batch_size=32,
        num_train_steps=20_000,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
    ),
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        wandb_enabled=False,
    ),
    # RoboArena & PolaRiS configs.
    *roboarena_config.get_roboarena_configs(),
    *polaris_config.get_polaris_configs(),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
