import dataclasses
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import torch

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


def test_tactile_history_timestamps_include_14_past_frames_and_current_frame():
    offsets = _data_loader._tactile_delta_timestamps(history=15, future_horizon=0, fps=30)  # noqa: SLF001
    np.testing.assert_allclose(offsets, np.arange(-14, 1) / 30)


@pytest.mark.parametrize(("config_name", "history", "stride"), [("square_encoder", 30, 1), ("egg_encoder", 11, 5)])
def test_encoder_configs_match_checkpoint_history(config_name, history, stride):
    config = _config.get_config(config_name)
    assert config.model.dynamic_history_len == history
    assert config.data.base_config.dynamic_history_len == history
    assert config.model.dynamic_history_stride == stride
    assert config.data.base_config.dynamic_history_stride == stride
    assert config.model.inputs_spec()[0].tactile.shape == (1, history, 9)
    assert not config.model.use_future_tactile_prediction


def test_egg_encoder_uses_scale_to_plate_dataset_and_square_training_settings():
    egg = _config.get_config("egg_encoder")
    square = _config.get_config("square_encoder")
    assert egg.data.repo_id == "VTLA/egg"
    assert egg.data.default_prompt == "Pick up the egg from the scale and place it into the pink plate."
    assert egg.data.repack_transforms == square.data.repack_transforms
    for field in [
        "weight_loader",
        "lr_schedule",
        "optimizer",
        "batch_size",
        "num_train_steps",
        "num_workers",
        "seed",
        "ema_decay",
    ]:
        assert getattr(egg, field) == getattr(square, field)
    assert egg.assets_dirs != square.assets_dirs


def test_sparse_tactile_timestamps_cover_50_frames_and_keep_future_targets_separate():
    offsets = _data_loader._tactile_delta_timestamps(11, 2, 30, history_stride=5)  # noqa: SLF001
    np.testing.assert_allclose(offsets, np.array([-50, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0, 1, 2]) / 30)


@pytest.mark.parametrize("kwargs", [{"history": 0}, {"history_stride": 0}, {"future_horizon": -1}, {"fps": 0}])
def test_tactile_timestamps_reject_invalid_sampling(kwargs):
    params = {"history": 11, "future_horizon": 0, "fps": 30, "history_stride": 5, **kwargs}
    with pytest.raises(ValueError, match="Tactile history|Future tactile horizon|Dataset FPS"):
        _data_loader._tactile_delta_timestamps(**params)  # noqa: SLF001


@pytest.mark.parametrize(("history_len", "history_stride"), [(1, 1), (15, 1), (30, 1), (11, 5)])
def test_dataset_receives_causal_history_and_dense_action_timestamps(monkeypatch, history_len, history_stride):
    config = _config.get_config("square_encoder")
    model_config = dataclasses.replace(
        config.model, dynamic_history_len=history_len, dynamic_history_stride=history_stride
    )
    data_config = dataclasses.replace(
        config.data.base_config,
        repo_id=config.data.repo_id,
        dynamic_history_len=history_len,
        dynamic_history_stride=history_stride,
    )
    captured = {}
    dataset = object()

    def create_dataset(repo_id, *, episodes, delta_timestamps):
        captured.update(delta_timestamps)
        return dataset

    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDatasetMetadata", lambda _: SimpleNamespace(fps=30))
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDataset", create_dataset)
    assert _data_loader.create_torch_dataset(data_config, 50, model_config) is dataset
    np.testing.assert_allclose(
        captured["observation.tactile"], np.arange((1 - history_len) * history_stride, 1, history_stride) / 30
    )
    np.testing.assert_allclose(captured["action"], np.arange(50) / 30)
    with pytest.raises(ValueError, match="length/stride must match"):
        _data_loader.create_torch_dataset(
            dataclasses.replace(data_config, dynamic_history_stride=history_stride + 1), 50, model_config
        )


def test_sparse_history_padding_stays_inside_episode():
    dataset = SimpleNamespace(
        episode_data_index={"from": torch.tensor([100]), "to": torch.tensor([200])},
        delta_indices={"observation.tactile": list(range(-50, 1, 5))},
    )
    query = _data_loader.lerobot_dataset.LeRobotDataset._get_query_indices  # noqa: SLF001
    indices, padding = query(dataset, 103, 0)
    assert indices["observation.tactile"] == [100] * 10 + [103]
    assert padding["observation.tactile_is_pad"].tolist() == [True] * 10 + [False]
    indices, padding = query(dataset, 160, 0)
    assert indices["observation.tactile"] == list(range(110, 161, 5))
    assert not padding["observation.tactile_is_pad"].any()


def test_egg_future_force_offsets_and_episode_tail(monkeypatch):
    config = _config.get_config("egg_encoder_future_force")
    model = config.model
    assert model.future_tactile_offsets == tuple(range(5, 56, 5))
    assert model.inputs_spec()[0].future_tactile.shape == (1, 11, 9)
    assert model.inputs_spec()[0].future_tactile_mask.shape == (1, 11)
    assert config.data.assets.assets_dir == "./assets/egg_encoder"
    captured = {}
    sentinel = object()

    def create_dataset(repo_id, *, episodes, delta_timestamps):
        captured.update(delta_timestamps)
        return sentinel

    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDatasetMetadata", lambda _: SimpleNamespace(fps=30))
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDataset", create_dataset)
    dc = dataclasses.replace(config.data.base_config, repo_id=config.data.repo_id)
    assert _data_loader.create_torch_dataset(dc, 50, model) is sentinel
    expected = np.r_[np.arange(-50, 1, 5), np.arange(5, 56, 5)]
    np.testing.assert_allclose(captured["observation.tactile"], expected / 30)
    np.testing.assert_allclose(captured["action"], np.arange(50) / 30)


def test_egg_future_force_padding_is_not_valid_supervision():
    config = _config.get_config("egg_encoder_future_force")
    offsets = list(range(-50, 1, 5)) + list(config.model.future_tactile_offsets)
    dataset = SimpleNamespace(
        episode_data_index={"from": torch.tensor([100]), "to": torch.tensor([200])},
        delta_indices={"observation.tactile": offsets},
    )
    indices, pad = _data_loader.lerobot_dataset.LeRobotDataset._get_query_indices(dataset, 190, 0)  # noqa: SLF001
    assert indices["observation.tactile"][11:] == [195] + [199] * 10
    assert pad["observation.tactile_is_pad"][11:].tolist() == [False] + [True] * 10


def test_torch_data_loader():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    assert len(batches) == 2
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_torch_data_loader_infinite():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4)
    data_iter = iter(loader)

    for _ in range(10):
        _ = next(data_iter)


def test_torch_data_loader_parallel():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, num_workers=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_with_fake_dataset():
    config = _config.get_config("debug")

    loader = _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == config.batch_size for x in jax.tree.leaves(batch))

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def test_with_real_dataset():
    config = _config.get_config("pi0_aloha_sim")
    config = dataclasses.replace(config, batch_size=4)

    loader = _data_loader.create_data_loader(
        config,
        # Skip since we may not have the data available.
        skip_norm_stats=True,
        num_batches=2,
        shuffle=True,
    )
    # Make sure that we can get the data config.
    assert loader.data_config().repo_id == config.data.repo_id

    batches = list(loader)

    assert len(batches) == 2

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)
