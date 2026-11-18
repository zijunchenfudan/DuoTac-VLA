import threading
import time

import numpy as np
import pytest

from . import deploy_square_encoder as deploy


def test_raw_force_conversion_and_invalid_angle():
    raw = np.zeros((5, 13))
    raw[:3, 0] = [100, 200, 300]
    raw[:3, 3] = [100, 200, 300]
    raw[:3, 6] = [0, 90, 65535]
    expected = [[0, 1, 1], [2, 0, 2], [0, 0, 3]]
    for value in [raw, raw.reshape(65)]:
        np.testing.assert_allclose(deploy.tactile_forces(value).reshape(3, 3), expected, atol=1e-6)


@pytest.mark.parametrize("shape", [(20,), (5, 4), (9,), (3, 3)])
def test_converted_force_inputs_are_not_selected_twice(shape):
    values = np.arange(np.prod(shape), dtype=float).reshape(shape)
    expected = np.arange(9) if np.prod(shape) == 9 else [0, 1, 2, 4, 5, 6, 8, 9, 10]
    np.testing.assert_array_equal(deploy.tactile_forces(values), expected)


def test_bad_tactile_inputs_fail_explicitly():
    with pytest.raises(ValueError, match="Unsupported"):
        deploy.tactile_forces(np.zeros((5, 1)))
    with pytest.raises(ValueError, match="non-finite"):
        deploy.tactile_forces(np.full(9, np.nan))


def test_history_repeats_actual_first_frame_and_resets_episode():
    history = deploy.TactileHistory()
    history.append(100.0, np.full(9, 7))
    np.testing.assert_array_equal(history.sample(100.0), np.full((11, 9), 7))
    history.reset()
    history.append(200.0, np.full(9, 3))
    np.testing.assert_array_equal(history.sample(200.0), np.full((11, 9), 3))


def test_history_samples_exact_training_offsets_and_keeps_current():
    history = deploy.TactileHistory()
    for frame in range(51):
        history.append(100 + frame / 30, np.full(9, frame))
    result = history.sample(100 + 50 / 30)
    assert result.shape == (11, 9)
    np.testing.assert_allclose(result[:, 0], np.arange(0, 51, 5), atol=1e-5)
    np.testing.assert_array_equal(result[-1], np.full(9, 50))


def test_history_uses_time_instead_of_poll_count_at_18hz():
    history = deploy.TactileHistory()
    # A linear signal permits exact interpolation onto the 30Hz/stride5 grid.
    for timestamp in np.linspace(100, 102, 37):
        history.append(timestamp, np.full(9, (timestamp - 100) * 30))
    np.testing.assert_allclose(history.sample(102)[:, 0], np.arange(10, 61, 5), atol=1e-5)


def test_history_rejects_large_sensor_gaps_and_future_requests():
    history = deploy.TactileHistory(max_gap=0.2)
    history.append(100, np.zeros(9))
    history.append(100.8, np.ones(9))
    with pytest.raises(RuntimeError, match="gap"):
        history.sample(100.8)
    with pytest.raises(ValueError, match="future"):
        history.sample(101)
    with pytest.raises(ValueError, match="increasing"):
        history.append(100.8, np.ones(9))


def test_history_pruning_retains_needed_span_and_does_not_fake_old_data():
    history = deploy.TactileHistory()
    for frame in range(601):
        history.append(frame / 30, np.full(9, frame))
    assert len(history.frames) < 100
    np.testing.assert_allclose(history.sample(20)[:, 0], np.arange(550, 601, 5), atol=1e-4)
    with pytest.raises(RuntimeError, match="evicted"):
        history.sample(18)


def test_plan_skips_elapsed_actions_and_preserves_30hz_time_at_18hz_control():
    actions = np.repeat(np.arange(50, dtype=float)[:, None], 8, axis=1)
    actions[:, 7] /= 50
    plan = deploy.Plan(actions, 100)
    assert plan.index(100.1) == 3
    np.testing.assert_allclose(plan.target(100.05)[:7], 1.5)
    assert plan.target(100.05)[7] == pytest.approx(1 / 50)
    # At physical time 1s, target index is 30 even if the SDK runs at 18Hz.
    np.testing.assert_allclose(plan.target(100 + 18 / 18)[:7], 30)
    assert plan.index(100 + 50 / 30) == 50
    np.testing.assert_allclose(plan.target(103)[:7], 49)


def test_plan_rejects_model_space_or_nonfinite_outputs():
    with pytest.raises(ValueError, match="50,8"):
        deploy.Plan(np.zeros((50, 32)), 0)
    with pytest.raises(ValueError, match="finite"):
        deploy.Plan(np.full((50, 8), np.nan), 0)


def test_explicit_image_channel_order():
    bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)
    np.testing.assert_array_equal(deploy.decode_image(bgr, "rgb"), [[[30, 20, 10]]])
    np.testing.assert_array_equal(deploy.decode_image(bgr, "bgr"), bgr)


class FakeRobot:
    def __init__(self):
        self.owners = set()
        self.commands = []
        self.reads = 0
        self.camera_reads = 0

    def get_robot_state(self):
        self.owners.add(threading.get_ident())
        self.reads += 1
        return {
            "arm_joints": {"left": np.ones(7), "right": np.zeros(7)},
            "hand_joints": {"right": np.zeros(6)},
            "hand_touch": {"right": np.full(9, self.reads)},
        }

    def read_head_jpeg(self):
        self.owners.add(threading.get_ident())
        self.camera_reads += 1
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def send_command(self, action):
        self.owners.add(threading.get_ident())
        self.commands.append(np.asarray(action).copy())


def test_single_sdk_owner_keeps_sampling_during_blocked_inference_and_tracks_command_state():
    env = FakeRobot()
    loop = deploy.RobotLoop(env, hz=100, initial_grip=0.25, left_grip=0, max_gap=0.2)
    loop.start()
    try:
        obs, stamp = loop.observation(image_order="rgb", gripper_source="last-command", max_age=1)
        assert obs["tactile"].shape == (11, 9)
        assert obs["state"][7] == pytest.approx(0.25)
        before = env.reads
        camera_before = env.camera_reads
        # Simulate a blocking remote infer call in the main thread.
        time.sleep(0.06)
        assert env.reads >= before + 2
        assert env.camera_reads == camera_before
        actions = np.zeros((50, 8))
        actions[:, :7] = 0.123
        actions[:, 7] = 0.7
        assert loop.install(deploy.Plan(actions, stamp))
        loop.wait_steps(4)
        obs, _ = loop.observation(image_order="rgb", gripper_source="last-command", max_age=1)
        assert obs["state"][7] == pytest.approx(0.7)
        measured, _ = loop.observation(image_order="rgb", gripper_source="measured", max_age=1)
        assert measured["state"][7] == 0
        np.testing.assert_allclose(env.commands[-1], [1] * 7 + [0] + [0.123] * 7 + [0.7])
        assert not loop.install(deploy.Plan(actions, stamp - 5))
    finally:
        loop.close()
    assert not loop.is_alive()
    assert env.owners == {loop.ident}
    assert env.camera_reads == 3


def test_sensor_error_reaches_main_thread():
    class BadRobot(FakeRobot):
        def get_robot_state(self):
            raise ValueError("broken sensor")

    loop = deploy.RobotLoop(BadRobot(), hz=30, initial_grip=0, left_grip=0, max_gap=0.2)
    loop.start()
    try:
        with pytest.raises(RuntimeError, match="I/O thread failed") as info:
            loop.observation(image_order="rgb", gripper_source="last-command", max_age=1)
        assert isinstance(info.value.__cause__, ValueError)
    finally:
        loop.close()


def test_help_and_argument_validation_do_not_need_robot_sdk():
    args = deploy.parse_args(["--image-order", "bgr"])
    assert args.exec_steps == 10
    assert args.control_hz == 30
    with pytest.raises(SystemExit):
        deploy.parse_args(["--image-order", "rgb", "--control-hz", "nan"])


def test_main_replans_with_fresh_command_state_and_stops_without_real_sdk(monkeypatch):
    from openpi_client import websocket_client_policy

    env = FakeRobot()
    env.prepare = lambda args: 0.25
    observed = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def get_server_metadata(self):
            return {}

        def infer(self, obs):
            observed.append(obs)
            if len(observed) == 3:
                raise KeyboardInterrupt
            # Sensor/command I/O must continue during this simulated RPC.
            before = env.reads
            time.sleep(0.04)
            assert env.reads >= before + 2
            actions = np.zeros((50, 8))
            actions[:, 7] = 0.6
            return {"actions": actions}

    monkeypatch.setattr(deploy, "RobotEnv", lambda args: env)
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", FakeClient)
    args = deploy.parse_args(["--image-order", "rgb", "--control-hz", "100", "--exec-steps", "3"])
    deploy.main(args)
    assert len(observed) == 3
    assert observed[0]["state"][7] == pytest.approx(0.25)
    assert observed[1]["state"][7] == pytest.approx(0.6)
    assert all(obs["tactile"].shape == (11, 9) for obs in observed)
    assert env.camera_reads == 3
    assert len(env.owners) == 1
    assert threading.get_ident() not in env.owners


def test_span50_stride5_input_contract_matches_server_configuration():
    from openpi.training import config

    model_config = config.get_config("square_encoder").model
    assert deploy.HISTORY_LEN == model_config.dynamic_history_len == 11
    assert deploy.HISTORY_STRIDE == model_config.dynamic_history_stride == 5
    np.testing.assert_allclose(deploy.TactileHistory().offsets, np.arange(-50, 1, 5) / 30)


def test_history_keeps_previous_force_values_and_current_separate():
    history = deploy.TactileHistory()
    history.append(100, np.full(9, 99))
    history.append(100 + 1 / 30, np.full(9, 2))
    result = history.sample(100 + 1 / 30)
    np.testing.assert_allclose(result[:-1], np.full((10, 9), 99), atol=1e-4)
    np.testing.assert_array_equal(result[-1], np.full(9, 2))
