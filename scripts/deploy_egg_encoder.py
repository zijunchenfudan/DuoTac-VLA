r"""xRocs client for egg_encoder with 11 historical tactile samples at stride 5.

Start the policy server with the trained checkpoint.
  uv run scripts/serve_policy.py policy:checkpoint --policy.config=egg_encoder \
    --policy.dir=checkpoints/egg_encoder/egg_encoder_span50_stride5/19999

Run on the robot machine with numpy, opencv-python, h5py, openpi-client and xRocs.
  python deploy.py --image-order rgb --exec-steps 30

The standalone client can be saved as deploy.py on the robot machine.
The task is to pick up the egg from the scale and place it into the pink plate.
The I/O thread records actual thumb, index and middle finger Fx/Fy/Fz forces.
At each camera observation, history is sampled on the training time grid
[t-50,t-45,...,t-5,t] at 30Hz, oldest first, giving raw float32 [11,9].
The interval is 5/30 seconds and the span is 50/30 seconds. Polling jitter is
interpolated by timestamp. Episode-start padding repeats the first measured
frame. Checkpoint assets provide normalization and action delta conversion.

Select --image-order rgb or bgr to match the actual egg training images.
Default initialization uses frame 10 of egg demonstration 1016_174003.
--init-pose-h5 selects another demonstration. The I/O thread executes plans
during inference with action targets aligned to the 30Hz dataset clock.
Training state[7] contains the expert gripper target. The default last-command
state approximates that convention using the last target actually sent.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np

LOGGER = logging.getLogger("egg_encoder_deploy")
DATASET_FPS = 30.0
HISTORY_LEN = 11
HISTORY_STRIDE = 5
ACTION_HORIZON = 50
PROMPT = "Pick up the egg from the scale and place it into the pink plate."

# /home/ps/dataset/egg/1016_174003/trajectory.hdf5, frame 10.
# Embed the verified values so the robot machine can use the short command.
DEFAULT_LEFT_ARM_POSE = (
    -0.4688229560852051,
    -1.1118006706237793,
    -0.18911170959472656,
    -0.8954372406005859,
    -0.926908016204834,
    -0.16750049591064453,
    0.22519779205322266,
)
DEFAULT_RIGHT_ARM_POSE = (
    -0.38857603073120117,
    -0.0497584342956543,
    0.5029058456420898,
    -1.413252353668213,
    -0.5083470344543457,
    -0.07112836837768555,
    0.1289072036743164,
)
DEFAULT_RIGHT_GRIPPER_COMMAND = 0.02024937694704038


def vector(value: Any, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name}: expected finite [{size}], got shape={result.shape}")
    return result.copy()


def tactile_forces(value: Any) -> np.ndarray:
    """65 raw channels / 20 converted channels / 9 selected forces -> [9]."""
    raw = np.asarray(value, dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("Tactile input contains non-finite values")
    if raw.shape in ((9,), (3, 3)):
        return raw.reshape(9).astype(np.float32)
    if raw.shape in ((20,), (5, 4)):
        return raw.reshape(5, 4)[:3, :3].reshape(9).astype(np.float32)
    if raw.shape not in ((65,), (5, 13)):
        raise ValueError(f"Unsupported tactile shape {raw.shape}; expected 65, 5x13, 20, 5x4, 9 or 3x3")
    selected = raw.reshape(5, 13)[:3, [0, 3, 6]]
    normal, tangent, theta = selected.T
    valid = theta != 65535
    radians = np.deg2rad(np.where(valid, theta, 0.0))
    fx = np.where(valid, tangent / 100.0 * np.sin(radians), 0.0)
    fy = np.where(valid, tangent / 100.0 * np.cos(radians), 0.0)
    return np.stack([fx, fy, normal / 100.0], axis=-1).reshape(9).astype(np.float32)


def measured_gripper(value: Any) -> float:
    """Legacy measurement estimate, used only with --gripper-state-source measured."""
    joints = vector(value, 6, "right hand joints") / 1000.0
    # Finger index 1 is fixed at 1.0 in the original mapping and must be excluded.
    return float(np.clip(np.mean(joints[[0, 2, 3, 4, 5]] / 0.5), 0.0, 1.0))


class TactileHistory:
    """Timestamped physical forces. Sample a fixed causal grid, oldest first."""

    def __init__(self, max_gap: float = 0.2):
        if not np.isfinite(max_gap) or max_gap <= 0:
            raise ValueError("max_gap must be finite and positive")
        self.max_gap = max_gap
        self.offsets = np.arange(1 - HISTORY_LEN, 1) * HISTORY_STRIDE / DATASET_FPS
        self.frames: deque[tuple[float, np.ndarray]] = deque()
        self.first: tuple[float, np.ndarray] | None = None

    def reset(self) -> None:
        self.frames.clear()
        self.first = None

    def append(self, timestamp: float, forces: Any) -> None:
        values = vector(forces, 9, "tactile forces")
        if not np.isfinite(timestamp) or (self.frames and timestamp <= self.frames[-1][0]):
            raise ValueError("Tactile timestamps must be finite and strictly increasing")
        if self.first is None:
            self.first = (timestamp, values.copy())
        self.frames.append((timestamp, values))
        # Retain the whole span plus one second of interpolation margin.
        cutoff = timestamp + self.offsets[0] - 1.0
        while len(self.frames) > 2 and self.frames[1][0] < cutoff:
            self.frames.popleft()

    def sample(self, timestamp: float) -> np.ndarray:
        if not self.frames or self.first is None:
            raise RuntimeError("No tactile observations yet")
        if not np.isfinite(timestamp) or timestamp > self.frames[-1][0] + 1e-9:
            raise ValueError("Cannot sample future tactile data")
        times = np.array([t for t, _ in self.frames])
        values = np.stack([x for _, x in self.frames])
        wanted = timestamp + self.offsets
        if np.any((wanted >= self.first[0]) & (wanted < times[0] - 1e-9)):
            raise RuntimeError("Requested tactile history was already evicted")
        # Only interpolate from samples no later than the reference observation.
        mask = times <= timestamp + 1e-9
        times, values = times[mask], values[mask]
        if len(times) == 0:
            raise ValueError("Reference time precedes this episode")
        upper = np.searchsorted(times, wanted, side="left").clip(0, len(times) - 1)
        lower = np.maximum(upper - 1, 0)
        between = (wanted > times[lower] + 1e-9) & (wanted < times[upper] - 1e-9)
        if np.any(between & (times[upper] - times[lower] > self.max_gap)):
            raise RuntimeError("Sensor gap is too large to interpolate tactile history")
        # Linear interpolation handles polling jitter; episode starts repeat the
        # actual first frame, rather than inventing a zero-force observation.
        result = np.stack([np.interp(wanted, times, values[:, d]) for d in range(9)], axis=-1)
        result[wanted < self.first[0]] = self.first[1]
        return result.astype(np.float32)


def decode_image(value: Any, order: str) -> np.ndarray:
    import cv2

    if order not in ("rgb", "bgr"):
        raise ValueError("Image order must be rgb or bgr")
    if isinstance(value, bytes):
        value = np.frombuffer(value, dtype=np.uint8)
    array = np.asarray(value)
    if array.ndim == 1:
        bgr = cv2.imdecode(array.astype(np.uint8), cv2.IMREAD_COLOR)
    elif array.ndim == 3 and array.shape[-1] == 3 and array.dtype == np.uint8:
        bgr = array
    else:
        raise ValueError(f"Expected JPEG bytes or a BGR uint8 image, got {array.shape}")
    if bgr is None:
        raise ValueError("Camera JPEG decode failed")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if order == "rgb" else bgr.copy()


@dataclass(frozen=True)
class Plan:
    actions: np.ndarray
    observation_time: float

    def __post_init__(self) -> None:
        actions = np.asarray(self.actions, dtype=np.float32)
        if actions.shape != (ACTION_HORIZON, 8) or not np.isfinite(actions).all():
            raise ValueError(f"Policy actions must be finite [{ACTION_HORIZON},8], got {actions.shape}")
        if not np.isfinite(self.observation_time):
            raise ValueError("Invalid observation timestamp")
        actions = actions.copy()
        actions[:, 7] = np.clip(actions[:, 7], 0.0, 1.0)
        object.__setattr__(self, "actions", actions)

    def index(self, timestamp: float) -> int:
        return max(0, int(np.floor((timestamp - self.observation_time) * DATASET_FPS + 1e-8)))

    def target(self, timestamp: float) -> np.ndarray:
        position = max(0.0, (timestamp - self.observation_time) * DATASET_FPS)
        index = min(int(position + 1e-8), len(self.actions) - 1)
        result = self.actions[index].copy()
        if index < len(self.actions) - 1:
            fraction = np.clip(position - index, 0.0, 1.0)
            result[:7] += fraction * (self.actions[index + 1, :7] - result[:7])
        # Gripper is held until its own target timestamp, not interpolated early.
        return result


class RobotEnv:
    """Adapter for the SDK calls in the user's original script."""

    def __init__(self, args: argparse.Namespace):
        if not args.xrocs_path.is_dir():
            raise FileNotFoundError(args.xrocs_path)
        sys.path.insert(0, str(args.xrocs_path))
        from xrocs.common.data_type import Joints
        from xrocs.core.config_loader import ConfigLoader
        from xrocs.core.station_loader import StationLoader

        self.joints_type = Joints
        config = ConfigLoader(str(args.robot_config)).get_config()
        self.station = StationLoader(config).generate_station_handle()
        self.station.connect()

    def prepare(self, args: argparse.Namespace) -> float:
        grip = args.initial_right_gripper_command
        if args.init_pose_h5 is None:
            left = vector(DEFAULT_LEFT_ARM_POSE, 7, "initial left arm")
            right = vector(DEFAULT_RIGHT_ARM_POSE, 7, "initial right arm")
            if grip is None:
                grip = DEFAULT_RIGHT_GRIPPER_COMMAND
            LOGGER.info("Using embedded egg initial pose from episode 1016_174003, frame 10")
        else:
            import h5py

            with h5py.File(args.init_pose_h5, "r") as file:
                left = vector(file["puppet/arm_left_position_align/data"][args.init_pose_index], 7, "initial left arm")
                right = vector(
                    file["puppet/arm_right_position_align/data"][args.init_pose_index], 7, "initial right arm"
                )
                if grip is None:
                    key = "master/end_effector_right_position_align/data"
                    if key not in file:
                        raise ValueError("HDF5 has no gripper target; set --initial-right-gripper-command")
                    value = np.asarray(file[key][args.init_pose_index]).reshape(-1)
                    if value.size != 1:
                        raise ValueError("Initial gripper target must be scalar; set --initial-right-gripper-command")
                    grip = float(value[0])
        if not np.isfinite(grip) or not 0 <= grip <= 1:
            raise ValueError("Initial right gripper command must be in [0,1]")
        for gripper in self.station.get_gripper_handle().values():
            gripper.open()
        time.sleep(2)
        self.station.get_robot_handle()["robot"].reach_target_joint(
            self.joints_type(np.concatenate([left, right]), num_of_dofs=14)
        )
        time.sleep(2)
        # Actually issue this target before using it as the last-command state.
        self.send_command(np.concatenate([left, [args.left_gripper_command], right, [grip]]))
        time.sleep(0.5)
        return grip

    def get_robot_state(self) -> dict:
        """Poll robot state for the control loop."""
        return self.station.get_robot_state()

    def read_head_jpeg(self) -> Any:
        images, _depths = self.station.get_camera_state()
        image = images["head"]
        if image is None:
            raise RuntimeError("Head camera returned no image")
        return bytes(image) if isinstance(image, bytes | bytearray) else np.asarray(image).copy()

    def send_command(self, action: np.ndarray) -> None:
        # execute_action only. station.step() also calls get_obs() and would
        # JPEG-encode the camera on every joint command.
        self.station.execute_action(self.station.decompose_action(action))


@dataclass(frozen=True)
class Snapshot:
    timestamp: float
    right_arm: np.ndarray
    right_hand: np.ndarray
    gripper_command: float
    jpeg: Any


class RobotLoop(threading.Thread):
    """Single SDK owner: poll sensors and execute plans while infer() blocks."""

    def __init__(
        self,
        env: Any,
        *,
        hz: float,
        initial_grip: float,
        left_grip: float,
        max_gap: float = 0.2,
    ):
        super().__init__(name="egg-encoder-robot-io", daemon=True)
        self.env = env
        self.period = 1.0 / hz
        self.last_grip = initial_grip
        self.left_grip = left_grip
        self.history = TactileHistory(max_gap)
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.error: Exception | None = None
        self.latest: Snapshot | None = None
        self.plan: Plan | None = None
        self.sent_steps = 0
        self.image_generation = 0
        self.image_ready = 0

    def run(self) -> None:
        left_hold = None
        last_right = None
        deadline = time.monotonic()
        try:
            while not self.stop_event.is_set():
                raw = self.env.get_robot_state()
                received = time.monotonic()
                right = vector(raw["arm_joints"]["right"], 7, "right arm")
                if left_hold is None:
                    left_hold = vector(raw["arm_joints"]["left"], 7, "left arm")
                    last_right = np.concatenate([right, [self.last_grip]])
                hand = np.asarray(raw["hand_joints"]["right"]).copy()
                forces = tactile_forces(raw["hand_touch"]["right"])
                with self.condition:
                    self.history.append(received, forces)
                    requested = self.image_generation
                    capture = self.image_ready < requested
                    grip = self.last_grip
                if capture:
                    # One JPEG per inference request, not once per joint command.
                    jpeg = self.env.read_head_jpeg()
                    with self.condition:
                        self.latest = Snapshot(received, right, hand, grip, jpeg)
                        self.image_ready = max(self.image_ready, requested)
                        self.condition.notify_all()
                with self.condition:
                    active = self.plan
                if active is not None:
                    last_right = active.target(time.monotonic())
                if self.stop_event.is_set():
                    break
                self.env.send_command(np.concatenate([left_hold, [self.left_grip], last_right]))
                with self.condition:
                    self.last_grip = float(last_right[7])
                    if active is self.plan and active is not None:
                        self.sent_steps += 1
                    self.condition.notify_all()
                deadline += self.period
                now = time.monotonic()
                # Never replay a backlog of late commands. Plan targets use
                # elapsed physical time, even if this SDK cannot reach 30Hz.
                deadline = max(deadline, now)
                self.stop_event.wait(max(0.0, deadline - now))
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.stop_event.set()
                self.condition.notify_all()

    def _check(self) -> None:
        if self.error is not None:
            raise RuntimeError("Robot I/O thread failed") from self.error
        if self.stop_event.is_set():
            raise RuntimeError("Robot I/O thread has stopped")

    def observation(self, *, image_order: str, gripper_source: str, max_age: float) -> tuple[dict, float]:
        with self.condition:
            request = self.image_generation + 1
            self.image_generation = request
            self.condition.notify_all()
            if not self.condition.wait_for(
                lambda: self.image_ready >= request or self.error is not None or self.stop_event.is_set(),
                timeout=5,
            ):
                raise TimeoutError("No camera frame received")
            self._check()
            snapshot = self.latest
            assert snapshot is not None
            if time.monotonic() - snapshot.timestamp > max_age:
                raise RuntimeError("Latest robot observation is stale")
            tactile = self.history.sample(snapshot.timestamp)
        grip = snapshot.gripper_command if gripper_source == "last-command" else measured_gripper(snapshot.right_hand)
        observation = {
            "images": {"camera_top": decode_image(snapshot.jpeg, image_order)},
            "state": np.concatenate([snapshot.right_arm, [grip]]).astype(np.float32),
            "prompt": PROMPT,
            "tactile": tactile,
        }
        return observation, snapshot.timestamp

    def install(self, plan: Plan) -> bool:
        with self.condition:
            self._check()
            if plan.index(time.monotonic()) >= ACTION_HORIZON:
                return False
            self.plan = plan
            self.sent_steps = 0
            return True

    def wait_steps(self, count: int) -> None:
        with self.condition:
            if not self.condition.wait_for(
                lambda: self.sent_steps >= count or self.stop_event.is_set(), timeout=max(5.0, count * self.period * 3)
            ):
                raise TimeoutError("Robot command loop did not progress")
            self._check()

    def close(self) -> None:
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        self.join(timeout=3)
        if self.is_alive():
            LOGGER.error("SDK call has not returned; the station must release its blocking I/O")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy-host", default="10.10.253.198")
    parser.add_argument("--policy-port", type=int, default=8000)
    parser.add_argument("--xrocs-path", type=Path, default=Path("/home/eai/Dev/xRocs"))
    parser.add_argument("--robot-config", type=Path, default=Path("/home/eai/Documents/configuration.toml"))
    parser.add_argument(
        "--init-pose-h5",
        type=Path,
        help="Override the embedded egg initial pose with a demonstration HDF5",
    )
    parser.add_argument("--init-pose-index", type=int, default=10)
    parser.add_argument("--initial-right-gripper-command", type=float)
    parser.add_argument("--left-gripper-command", type=float, default=0.0)
    parser.add_argument("--image-order", choices=("rgb", "bgr"), required=True)
    parser.add_argument("--gripper-state-source", choices=("last-command", "measured"), default="last-command")
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument(
        "--exec-steps",
        type=int,
        default=10,
        help="Control ticks before requesting a new chunk; I/O continues during inference",
    )
    parser.add_argument("--max-sensor-gap", type=float, default=0.2)
    parser.add_argument("--max-observation-age", type=float, default=0.2)
    args = parser.parse_args(argv)
    for name in ["control_hz", "max_sensor_gap", "max_observation_age"]:
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if not 1 <= args.exec_steps <= ACTION_HORIZON or args.init_pose_index < 0:
        parser.error("exec-steps must be 1..50 and init-pose-index must be nonnegative")
    for name in ["left_gripper_command", "initial_right_gripper_command"]:
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or not 0 <= value <= 1):
            parser.error(f"--{name.replace('_', '-')} must be in [0,1]")
    return args


def main(args: argparse.Namespace) -> None:
    from openpi_client import websocket_client_policy

    client = websocket_client_policy.WebsocketClientPolicy(host=args.policy_host, port=args.policy_port)
    LOGGER.info(
        "Serve with --policy.config=egg_encoder; actual force history [%d,9], interval %.3fs, span %.3fs",
        HISTORY_LEN,
        HISTORY_STRIDE / DATASET_FPS,
        (HISTORY_LEN - 1) * HISTORY_STRIDE / DATASET_FPS,
    )
    LOGGER.info(
        "Image order=%s; gripper state=%s; server metadata=%s",
        args.image_order,
        args.gripper_state_source,
        client.get_server_metadata(),
    )
    env = RobotEnv(args)
    initial_grip = env.prepare(args)
    loop = RobotLoop(
        env,
        hz=args.control_hz,
        initial_grip=initial_grip,
        left_grip=args.left_gripper_command,
        max_gap=args.max_sensor_gap,
    )
    loop.start()
    stale_count = 0
    try:
        while True:
            observation, stamp = loop.observation(
                image_order=args.image_order, gripper_source=args.gripper_state_source, max_age=args.max_observation_age
            )
            started = time.monotonic()
            result = client.infer(observation)
            plan = Plan(result["actions"], stamp)
            if not loop.install(plan):
                stale_count += 1
                LOGGER.info(
                    "Discarding expired chunk (age %.3fs); requesting a fresh observation", time.monotonic() - stamp
                )
                if stale_count >= 3:
                    raise RuntimeError(
                        "Three consecutive chunks arrived after their 50/30s horizon; server is too slow"
                    )
                continue  # Cold server/JIT warmup may expire the first request.
            stale_count = 0
            age = time.monotonic() - stamp
            LOGGER.info(
                "infer=%.3fs, observation age=%.3fs, first usable action=%d, tactile=%s",
                time.monotonic() - started,
                age,
                plan.index(time.monotonic()),
                observation["tactile"].shape if "tactile" in observation else None,
            )
            remaining_ticks = max(1, int((ACTION_HORIZON / DATASET_FPS - age) * args.control_hz))
            loop.wait_steps(min(args.exec_steps, remaining_ticks))
    except KeyboardInterrupt:
        LOGGER.info("Interrupted")
    finally:
        loop.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main(parse_args())
