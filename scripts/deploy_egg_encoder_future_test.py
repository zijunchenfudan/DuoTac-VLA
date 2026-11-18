"""Egg deployment contract checks without connecting to a robot or policy server."""

import threading
import time

import numpy as np
import pytest

from . import deploy_egg_encoder_future as deploy
from .deploy_square_encoder_test import FakeRobot


def test_egg_history_uses_dataset_time_grid_with_polling_jitter():
    history = deploy.TactileHistory()
    # Poll at 18Hz, but reconstruct the training grid at 5/30 second intervals.
    for timestamp in np.linspace(100, 102, 37):
        history.append(timestamp, np.full(9, (timestamp - 100) * 30))
    value = history.sample(102)
    np.testing.assert_allclose(value[:, 0], np.arange(10, 61, 5), atol=1e-5)
    assert value.shape == (11, 9)
    history.reset()
    history.append(200, np.full(9, 7))
    np.testing.assert_array_equal(history.sample(200), np.full((11, 9), 7))


def test_initial_pose_is_explicit_and_auxiliary_future_values_are_not_cli_inputs():
    with pytest.raises(SystemExit):
        deploy.parse_args(["--image-order", "rgb"])
    args = deploy.parse_args(["--image-order", "rgb", "--init-pose-h5", "egg.hdf5"])
    assert str(args.init_pose_h5) == "egg.hdf5"
    assert args.control_hz == 30
    assert args.exec_steps == 10
    assert not args.no_tactile


def test_client_payload_matches_egg_server_and_keeps_sensor_io_running(monkeypatch):
    from openpi_client import websocket_client_policy

    from openpi import transforms
    from openpi.training import config

    cfg = config.get_config("egg_encoder_future")
    assert cfg.model.dynamic_history_len == deploy.HISTORY_LEN
    assert cfg.model.dynamic_history_stride == deploy.HISTORY_STRIDE
    assert cfg.model.action_horizon == deploy.ACTION_HORIZON
    assert cfg.data.default_prompt == deploy.PROMPT

    env = FakeRobot()
    env.prepare = lambda args: 0.25
    requests = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def get_server_metadata(self):
            return {}

        def infer(self, observation):
            requests.append(observation)
            if len(requests) == 3:
                raise KeyboardInterrupt
            before = env.reads
            time.sleep(0.04)
            assert env.reads > before
            actions = np.zeros((50, 8))
            actions[:, 7] = 0.6
            return {"actions": actions}

    monkeypatch.setattr(deploy, "RobotEnv", lambda args: env)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", FakeClient)
    args = deploy.parse_args(
        [
            "--image-order",
            "rgb",
            "--init-pose-h5",
            "egg.hdf5",
            "--control-hz",
            "100",
            "--exec-steps",
            "3",
        ]
    )
    deploy.main(args)
    split = transforms.SelectDynamicTactileHistory(
        deploy.HISTORY_LEN,
        len(cfg.model.future_tactile_offsets),
        allow_history_only=True,
    )
    for request in requests:
        assert set(request) == {"images", "state", "prompt", "tactile"}
        assert request["state"].shape == (8,)
        assert request["tactile"].shape == (11, 9)
        assert request["prompt"] == cfg.data.default_prompt
        assert "future_tactile" not in split(dict(request))
    assert requests[0]["state"][7] == pytest.approx(0.25)
    assert requests[1]["state"][7] == pytest.approx(0.6)
    assert len(env.owners) == 1
    assert threading.get_ident() not in env.owners
    assert env.camera_reads == 3


def test_optional_vision_only_mode_does_not_require_touch_sensor():
    class VisionRobot(FakeRobot):
        def get_robot_state(self):
            value = super().get_robot_state()
            del value["hand_touch"]
            return value

    env = VisionRobot()
    loop = deploy.RobotLoop(env, hz=100, initial_grip=0.25, left_grip=0, max_gap=0.2, use_tactile=False)
    loop.start()
    try:
        observation, _ = loop.observation(image_order="rgb", gripper_source="last-command", max_age=1)
        assert "tactile" not in observation
        assert observation["prompt"] == deploy.PROMPT
    finally:
        loop.close()
