import dataclasses

import jax
import numpy as np

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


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


def test_stage_signal_distribution(
    config_name: str = "duotac_vla_blind_grasping",
    num_batches: int = 30,
    stage_state_index: int = 7,
):
    """Print the normalized stage signal used by stage-aware gating.

    This helps locate the OPEN/PRE_CONTACT boundary. After normalization, raw
    zero is no longer zero, so infer the stage boundary from the distribution.
    """
    config = _config.get_config(config_name)
    config = dataclasses.replace(config, batch_size=8)

    loader = _data_loader.create_data_loader(
        config,
        skip_norm_stats=False,    # Keep norm_stats because the normalized distribution is required.
        num_batches=num_batches,
        shuffle=True,
    )

    g_all = []
    for obs, actions in loader:
        g = np.asarray(obs.state)[:, stage_state_index]   # [B]
        g_all.append(g)
        # Also print the last action dimension (gripper command) for comparison.
        a_g = np.asarray(actions)[:, :, stage_state_index]   # [B, AH]
        g_all.append(a_g.flatten())

    g_all = np.concatenate(g_all)
    print(f"\n===== stage signal @ state[:, {stage_state_index}] (normalized) =====")
    print(f"  count = {len(g_all)}")
    print(f"  min   = {g_all.min():.4f}")
    print(f"  max   = {g_all.max():.4f}")
    print(f"  mean  = {g_all.mean():.4f}")
    print(f"  std   = {g_all.std():.4f}")
    print("  Quantiles:")
    for q in [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]:
        print(f"    p{int(q*100):02d}  = {np.quantile(g_all, q):+.4f}")

    # Histogram: find two modes; the midpoint between open and closed clusters is the threshold.
    print("\n  Histogram (40 bins, full range):")
    hist, edges = np.histogram(g_all, bins=40, range=(g_all.min(), g_all.max()))
    bar_max = max(hist.max(), 1)
    for left, h in zip(edges[:-1], hist):
        bar = "#" * int(h * 60 / bar_max)
        print(f"    [{left:+.3f}]  {bar}  ({h})")

    # Suggest a threshold automatically using the sparsest bin near the median (the valley).
    valley_bin = int(np.argmin(hist))
    suggested = (edges[valley_bin] + edges[valley_bin + 1]) / 2
    print(f"\n  Valley-bin center ~= {suggested:+.4f} "
          "(starting point for static_route_activation_threshold)")
    print(f"  PRE_CONTACT begins iff state[:, {stage_state_index}] > {suggested:+.4f}")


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
