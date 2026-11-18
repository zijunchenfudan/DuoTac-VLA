"""Compare the architecture-check shake runs on held-out episodes.

The two TrainConfigs train on the same 135 episodes. This script scores only the
15 episodes they never saw. Both policies get the same sampling noise, and the
reported errors are in the dataset's raw action units.
"""

import argparse
import json
import pathlib

import av
import numpy as np
import pandas as pd

import openpi.policies.policy_config as policy_config
import openpi.training.config as train_config

DATA = pathlib.Path("/home/ps/dataset/VTLA/Shake_3_Bottles")
HORIZON = 50
RUNS = (
    ("notactile", "duotac_arch_shake_notactile", "notactile"),
    ("prompt", "duotac_arch_shake_prompt", "prompt"),
)


def load_episode(ep: int):
    path = DATA / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
    frame = pd.read_parquet(path)
    state = np.stack(frame["observation.state"].to_numpy()).astype(np.float32)
    tactile = np.stack(frame["observation.tactile"].to_numpy()).astype(np.float32)
    action = np.stack(frame["action"].to_numpy()).astype(np.float32)
    return state, tactile, action


def load_frames(ep: int, indices: list[int]) -> dict[int, np.ndarray]:
    path = DATA / "videos" / "chunk-000" / "observation.images.camera_top" / f"episode_{ep:06d}.mp4"
    needed = set(indices)
    frames = {}
    container = av.open(str(path))
    for i, frame in enumerate(container.decode(video=0)):
        if i in needed:
            frames[i] = frame.to_ndarray(format="rgb24")
        if i >= max(needed):
            break
    container.close()
    missing = needed - frames.keys()
    if missing:
        raise RuntimeError(f"episode {ep} missing frames {sorted(missing)[:5]}")
    return frames


def score(policy, episodes, frames, prompt: str) -> dict[str, float]:
    step_joint, step_grip, chunk_joint, chunk_grip = [], [], [], []
    base_joint, base_grip, base_chunk_joint, base_chunk_grip = [], [], [], []
    for ep, (state, tactile, action, times) in episodes.items():
        for t in times:
            noise = np.random.default_rng(ep * 1_000_003 + t).standard_normal((HORIZON, 32)).astype(np.float32)
            pred = np.asarray(
                policy.infer(
                    {
                        "images": {"camera_top": frames[ep][t]},
                        "state": state[t],
                        "tactile": tactile[t],
                        "prompt": prompt,
                    },
                    noise=noise,
                )["actions"],
                dtype=np.float32,
            )
            gt = action[t : t + HORIZON]
            err = np.abs(pred - gt)
            step_joint.append(err[0, :7].mean())
            step_grip.append(err[0, 7])
            chunk_joint.append(err[:, :7].mean())
            chunk_grip.append(err[:, 7].mean())
            step_base = np.abs(state[t] - action[t])
            chunk_base = np.abs(action[t : t + HORIZON] - state[t])
            base_joint.append(step_base[:7].mean())
            base_grip.append(step_base[7])
            base_chunk_joint.append(chunk_base[:, :7].mean())
            base_chunk_grip.append(chunk_base[:, 7].mean())
    return {
        "n": len(step_joint),
        "step_joint_mae": float(np.mean(step_joint)),
        "step_grip_mae": float(np.mean(step_grip)),
        "chunk_joint_mae": float(np.mean(chunk_joint)),
        "chunk_grip_mae": float(np.mean(chunk_grip)),
        "persist_step_joint_mae": float(np.mean(base_joint)),
        "persist_step_grip_mae": float(np.mean(base_grip)),
        "persist_chunk_joint_mae": float(np.mean(base_chunk_joint)),
        "persist_chunk_grip_mae": float(np.mean(base_chunk_grip)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=3999)
    parser.add_argument("--stride", type=int, default=40)
    parser.add_argument("--out", default="eval_results/duotac_arch_shake.json")
    args = parser.parse_args()

    holdout = train_config._SHAKE_ARCH_EVAL_EPISODES
    prompt = train_config._SHAKE_ARCH_PROMPT
    episodes = {}
    frames = {}
    for ep in holdout:
        state, tactile, action = load_episode(ep)
        times = list(range(0, len(action) - HORIZON, args.stride))
        episodes[ep] = (state, tactile, action, times)
        frames[ep] = load_frames(ep, times)
        print(f"episode {ep}: {len(times)} queries", flush=True)

    results = {"holdout_episodes": list(holdout), "stride": args.stride, "step": args.step}
    for label, config_name, exp_name in RUNS:
        checkpoint = pathlib.Path("checkpoints") / config_name / exp_name / str(args.step)
        print(f"loading {checkpoint}", flush=True)
        cfg = train_config.get_config(config_name)
        policy = policy_config.create_trained_policy(cfg, checkpoint, default_prompt=prompt)
        results[label] = score(policy, episodes, frames, prompt)
        print(label, json.dumps(results[label]), flush=True)
        del policy

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out.resolve()}")


if __name__ == "__main__":
    main()
