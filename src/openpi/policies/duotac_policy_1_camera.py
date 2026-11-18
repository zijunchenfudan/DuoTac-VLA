import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_duotac_example(num_arms: int = 1) -> dict:
    """Create a random single-camera DuoTac-VLA input example.

    num_arms=1 时 state 8 维、触觉 20 维；num_arms=2 时 state 16 维、触觉 40 维
    （按臂优先拼接：前 20 维臂0、后 20 维臂1）。
    """
    return {
        "state": np.random.rand(8 * num_arms),
        "images": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "tactile": np.random.rand(20 * num_arms),
        "prompt": "Pick and place two green tennis balls into the bowl",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class DuoTacInputs(transforms.DataTransformFn):
    """Map a single-camera sample to the DuoTac-VLA input schema."""
    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference.
        # Keep this for your own dataset, but if your dataset stores the images
        # in a different key than "observation/image" or "observation/wrist_image",
        # you should change it below.
        top_image = _parse_image(data["images"]["camera_top"])

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["state"],
            "image": {
                "base_0_rgb": top_image,
                "left_wrist_0_rgb": np.zeros_like(top_image),
                # Pad any non-existent images with zero-arrays of the appropriate shape.
                "right_wrist_0_rgb": np.zeros_like(top_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
                # We only mask padding images for pi0 model, not pi0-FAST. Do not change this for your own dataset.
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        if "tactile" in data:
            inputs["tactile"] = np.asarray(data["tactile"], dtype=np.float32)
        if "tactile_is_pad" in data:
            inputs["tactile_is_pad"] = np.asarray(data["tactile_is_pad"], dtype=bool)

        # Pad actions to the model action dimension. Keep this for your own dataset.
        # Actions are only available during training.
        if "actions" in data:
            inputs["actions"] = data["actions"]

        # Pass the prompt (aka language instruction) to the model.
        # Keep this for your own dataset (but modify the key if the instruction is not
        # stored in "prompt"; the output dict always needs to have the key "prompt").
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class DuoTacOutputs(transforms.DataTransformFn):
    """Convert DuoTac-VLA outputs back to the dataset-specific action format.

    This transform is used only for inference. Adjust the action dimension for a
    different robot embodiment.

    action_dim 为机器人真实动作维度：单臂 8 维，双臂 16 维（每臂 7 关节 + 1 夹爪）。
    数据工厂按模型配置的臂数自动传入，其它构型直接显式指定即可。
    """

    action_dim: int = 8

    def __call__(self, data: dict) -> dict:
        # Only return the first N actions -- since we padded actions above to fit the model action
        # dimension, we need to now parse out the correct number of actions in the return dict.
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}
