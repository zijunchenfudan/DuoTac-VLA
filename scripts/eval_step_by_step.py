import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchvision
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Optional
from collections import deque

# OpenPI imports
from openpi_client import image_tools
from openpi_client import websocket_client_policy

# ==========================================
# Configuration
# ==========================================

# Dataset configuration. Keep private filesystem locations outside the source tree.
DATASET_ROOT = os.environ.get("DUOTAC_DATASET_ROOT", "/path/to/tactile_dataset")
TEST_EPISODE_PATH = os.environ.get(
    "DUOTAC_TEST_EPISODE",
    os.path.join(DATASET_ROOT, "data", "chunk-000", "episode_000001.parquet"),
)
OUTPUT_DIR = os.environ.get("DUOTAC_EVAL_OUTPUT_DIR", "./eval_results")

CAMERA_MAPPING = {
    "camera_top": "camera_top",
    "camera_left": "camera_left", 
    "camera_right": "camera_right", 
}

TACTILE_HISTORY_LEN = 30

# ==========================================
# 1. Plotting utilities for 16-dimensional actions
# ==========================================

def plot_dims_compare(
    gt_list: List[List[float]],
    pred_list: List[List[float]],
    out_path: str,
    title: str = None,
):
    """Plot ground truth against predictions for 16-dimensional dual-arm actions."""
    gt_array = np.array(gt_list)
    pred_array = np.array(pred_list)
    
    dims = gt_array.shape[1]
    
    # Define names for all 16 dimensions.
    if dims == 16:
        dim_names = [
            # Left arm (0-7).
            'Left_J1', 'Left_J2', 'Left_J3', 'Left_J4', 'Left_J5', 'Left_J6', 'Left_J7', 'Left_Grip',
            # Right arm (8-15).
            'Right_J1', 'Right_J2', 'Right_J3', 'Right_J4', 'Right_J5', 'Right_J6', 'Right_J7', 'Right_Grip'
        ]
    elif dims == 14: # Assume grippers are excluded.
        dim_names = [f"Left_J{i+1}" for i in range(7)] + [f"Right_J{i+1}" for i in range(7)]
    elif dims == 8: # Single arm.
        dim_names = ['Joint_1', 'Joint_2', 'Joint_3', 'Joint_4', 'Joint_5', 'Joint_6', 'Joint_7', 'Gripper']
    else:
        dim_names = [f"Dim {i}" for i in range(dims)]

    # Scale figure height because 16 subplots require a tall image.
    fig_height = max(3 * dims, 20) 
    fig, axes = plt.subplots(dims, 1, sharex=True, figsize=(12, fig_height))
    
    if dims == 1: axes = [axes]
    
    x_values = range(len(gt_list))

    for d, ax in enumerate(axes):
        y_gt = gt_array[:, d]
        y_pr = pred_array[:, d]

        # Plot curves.
        ax.plot(x_values, y_gt, label="Ground Truth", color='tab:blue', linewidth=2, alpha=0.8)
        ax.plot(x_values, y_pr, linestyle="--", label="Prediction", color='tab:orange', linewidth=2, alpha=0.9)
        
        # Plot the error region.
        ax.fill_between(x_values, y_gt, y_pr, alpha=0.1, color='red', label="Error")

        # Set the y-axis label.
        current_name = dim_names[d] if d < len(dim_names) else f"Dim {d}"
        ax.set_ylabel(current_name, fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Compute mean absolute error (MAE).
        mae = np.mean(np.abs(y_gt - y_pr))
        
        # Display grippers separately because they are usually in [0, 1] or binary.
        is_gripper = "Grip" in current_name or "gripper" in current_name.lower()
        if is_gripper:
             ax.set_ylim(-0.1, 1.1) # Assume grippers are normalized to [0, 1].
        
        ax.text(0.98, 0.92, f"MAE: {mae:.4f}", transform=ax.transAxes, ha="right", 
                bbox=dict(boxstyle="round", fc="white", alpha=0.8))

        if d == 0:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel("Timestep")
    if title:
        fig.suptitle(title, y=0.998, fontsize=16)

    plt.tight_layout(rect=[0, 0.03, 1, 0.99]) # Leave room for the title.
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=100) # Keep the output image reasonably sized.
    plt.close()
    print(f"Saved comparison plot: {out_path}")

# ==========================================
# 2. Video-reading utilities
# ==========================================

def get_frames_from_video(video_path: str, timestamps: List[float], tolerance_s=0.1):
    """Read a video and extract frames at the requested timestamps."""
    if not os.path.exists(video_path):
        print(f"Error: video file does not exist: {video_path}")
        return [np.zeros((224, 224, 3), dtype=np.uint8) for _ in timestamps]

    try:
        torchvision.set_video_backend("pyav")
    except Exception as e:
        print(f"Warning: Could not set pyav backend: {e}")
        
    reader = torchvision.io.VideoReader(str(video_path), "video")
    frames = []
    
    current_idx = 0
    if current_idx >= len(timestamps):
        return frames

    target_ts = timestamps[current_idx]
    
    # Iterate sequentially, assuming video frame rate corresponds to the timestamps.
    for frame in reader:
        pts = frame['pts'] # pts is in seconds.
        
        # Passing the target timestamp plus tolerance means the target frame was missed or absent.
        if pts > target_ts + tolerance_s:
             # Simple skip logic; production use may require more sophisticated seeking.
             pass

        if abs(pts - target_ts) < tolerance_s:
            img_tensor = frame['data'] # C, H, W
            img_np = img_tensor.permute(1, 2, 0).numpy() # -> H, W, C
            frames.append(img_np)
            
            current_idx += 1
            if current_idx >= len(timestamps):
                break
            target_ts = timestamps[current_idx]
            
    # Pad missing frames when the video is shorter than the parquet data.
    while len(frames) < len(timestamps):
        frames.append(frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.uint8))
        
    return frames

# ==========================================
# 3. Main evaluation logic
# ==========================================

def evaluate_episode(parquet_path, dataset_root, output_dir):
    path_obj = Path(parquet_path)
    chunk_name = path_obj.parent.name 
    episode_name = path_obj.name
    
    print(f"===== Processing: {episode_name} =====")
    
    # 1. Read parquet data.
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    timestamps = df['timestamp'].tolist()

    records = df.to_dict("records")
    
    # Check action dimensions.
    sample_action = np.array(records[0]['action'])
    print(f"Detected action shape: {sample_action.shape}")
    if sample_action.shape[0] != 16:
        print("Warning: action dimension is not 16; check the dataset or plotting code")

    # 2. Read video frames from all cameras.
    video_frames_map = {}
    video_root_base = os.path.join(dataset_root, "videos", chunk_name)
    video_filename = episode_name.replace(".parquet", ".mp4")

    print(f"Loading video frames from three views ({len(timestamps)} frames total)...")
    
    # Iterate over mappings defined in the configuration.
    for model_key, dataset_suffix in CAMERA_MAPPING.items():
        # Build path: .../videos/chunk-000/observation.images.camera_top/episode_000001.mp4
        video_dir_name = f"observation.images.{dataset_suffix}"
        video_path = os.path.join(video_root_base, video_dir_name, video_filename)
        
        print(f"  - Loading {model_key} from {dataset_suffix}...")
        frames = get_frames_from_video(video_path, timestamps)
        video_frames_map[model_key] = frames

    # 3. Run inference frame by frame.
    gt_actions = []
    pred_actions = []
    tactile_buffer = deque(maxlen=TACTILE_HISTORY_LEN)
    
    print("Starting inference...")
    client = websocket_client_policy.WebsocketClientPolicy(host="localhost", port=8000)

    # Show progress with tqdm.
    for i, row in tqdm(enumerate(records), total=len(records)):
        # --- Build ground truth ---
        gt_action = np.array(row['action'], dtype=np.float32)
        
        # --- Build the OpenPI input example ---
        # 1. Images.
        current_images = {}
        for key, frames in video_frames_map.items():
            raw_img = frames[i]
            current_images[key] = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(raw_img, 224, 224)
            )
            
        # 2. State (assuming observation.state contains robot proprioception).
        state = np.array(row['observation.state'], dtype=np.float32)
        
        # 3. Tactile data, if present.
        tactile = None
        if 'observation.tactile' in row and row['observation.tactile'] is not None:
            # Extract current-frame tactile data, assumed to have shape (10, 12).
            current_tactile = row['observation.tactile']
            current_tactile = np.vstack(current_tactile).astype(np.float32)
            
            # Cold start: fill the entire 30-frame buffer with the first frame.
            if len(tactile_buffer) == 0:
                for _ in range(TACTILE_HISTORY_LEN):
                    tactile_buffer.append(current_tactile)
            else:
                # Normal case: append the current frame and evict the oldest automatically.
                tactile_buffer.append(current_tactile)
                
            # Stack the 30 buffered frames into shape (30, 10, 12).
            tactile = np.stack(tactile_buffer, axis=0)

        force = None
        if 'observation.force' in row and row['observation.force'] is not None:
            force = np.array(row['observation.force'], dtype=np.float32)
        
        # 4. Build the input dictionary.
        example = {
            "images": current_images,
            "state": state,
            "tactile": tactile,
            "force": force,
            "prompt": "Insert the charging cable into the fixed phone.",
        }
        
        # --- Model inference ---
        action_chunk = client.infer(example)["actions"]
        
        if isinstance(action_chunk, torch.Tensor):
            action_chunk = action_chunk.cpu().numpy()
        else:
            action_chunk = np.array(action_chunk)
            
        # DuoTac-VLA outputs an action chunk; use step 0 as the current closed-loop action.
        # Open-loop evaluation can compare the whole chunk; this performs closed-loop simulation.
        current_pred_action = action_chunk[0]
        
        gt_actions.append(gt_action)
        pred_actions.append(current_pred_action)

    # 4. Plot and save results.
    out_plot_path = os.path.join(output_dir, f"eval_{chunk_name}_{episode_name.replace('.parquet', '.png')}")
    plot_dims_compare(
        gt_actions,
        pred_actions,
        out_plot_path,
        title=f"DuoTac-VLA Prediction vs GT ({episode_name})"
    )

# ==========================================
# Main program
# ==========================================
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    evaluate_episode(TEST_EPISODE_PATH, DATASET_ROOT, OUTPUT_DIR)
