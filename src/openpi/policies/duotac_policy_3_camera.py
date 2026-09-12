import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class DuoTacInputs(transforms.DataTransformFn):
    """Map a three-camera sample to the DuoTac-VLA input schema."""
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
        left_image = _parse_image(data["images"]["camera_left"])
        right_image = _parse_image(data["images"]["camera_right"])

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["state"],
            "image": {
                "base_0_rgb": top_image,
                "left_wrist_0_rgb": left_image,
                "right_wrist_0_rgb": right_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if "tactile" in data:
            inputs["tactile"] = data["tactile"]
        
        if "force" in data:
            inputs["force"] = data["force"]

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
    三相机构型默认双臂，数据工厂会按模型配置的臂数覆盖该值。
    """

    action_dim: int = 16

    def __call__(self, data: dict) -> dict:
        # Only return the first N actions -- since we padded actions above to fit the model action
        # dimension, we need to now parse out the correct number of actions in the return dict.
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}
