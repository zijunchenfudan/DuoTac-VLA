"""Check that the zero-force ablation keeps the baseline model and both input paths."""

import copy

from flax import nnx
import jax
import numpy as np
import pytest

from openpi import transforms as _transforms
from openpi.models.pi0 import DynamicTactileEncoder
from openpi.policies import policy_config
from openpi.training import config
from openpi.training import data_loader


def test_zero_force_config_preserves_baseline_training_and_trainable_tactile_tokens():
    baseline = config.get_config("egg_encoder")
    control = config.get_config("egg_encoder_zero_force")
    for field in (
        "model",
        "weight_loader",
        "lr_schedule",
        "optimizer",
        "batch_size",
        "num_train_steps",
        "num_workers",
        "seed",
        "ema_decay",
        "save_interval",
        "log_interval",
    ):
        assert getattr(control, field) == getattr(baseline, field), field
    assert control.data.repo_id == baseline.data.repo_id
    assert control.data.default_prompt == baseline.data.default_prompt
    assert control.data.base_config == baseline.data.base_config
    assert control.data.repack_transforms == baseline.data.repack_transforms
    assert control.data.zero_tactile_force
    assert not baseline.data.zero_tactile_force
    assert control.data.assets == config.AssetsConfig(assets_dir="./assets/egg_encoder", asset_id="VTLA/egg")
    assert control.model.inputs_spec()[0].tactile.shape == (1, 11, 9)
    assert control.model.use_dynamic_route
    assert not control.model.use_future_tactile_prediction
    assert control.assets_dirs != baseline.assets_dirs

    frozen = nnx.filterlib.to_predicate(control.freeze_filter)
    original_frozen = nnx.filterlib.to_predicate(baseline.freeze_filter)
    for path in (
        ("PaliGemma", "llm", "layers", "attn", "q_einsum", "w"),
        ("PaliGemma", "llm", "layers", "attn", "q_einsum", "lora_a"),
        ("dynamic_tactile_encoder", "linear_in", "kernel"),
        ("dynamic_tactile_encoder", "linear_out", "kernel"),
        ("dynamic_tactile_encoder", "finger_identity_emb", "embedding"),
    ):
        assert frozen(path, None) == original_frozen(path, None)
        if path[0] == "dynamic_tactile_encoder":
            assert not frozen(path, None)


@pytest.mark.parametrize("client_channels", [20, 9, None])
def test_zero_force_training_and_serving_match_baseline_normalized_raw_zero(monkeypatch, tmp_path, client_channels):
    control = config.get_config("egg_encoder_zero_force")
    baseline = config.get_config("egg_encoder")

    def stats(width):
        return _transforms.NormStats(
            mean=np.zeros(width, np.float32),
            std=np.ones(width, np.float32),
            q01=np.linspace(-4, -2, width, dtype=np.float32),
            q99=np.linspace(1, 3, width, dtype=np.float32),
        )

    norm_stats = {"state": stats(8), "actions": stats(8), "tactile": stats(9)}
    monkeypatch.setattr(config.DataConfigFactory, "_load_norm_stats", lambda *_: norm_stats)
    dc = control.data.create(control.assets_dirs, control.model)
    baseline_dc = baseline.data.create(baseline.assets_dirs, baseline.model)
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    state = rng.random(8).astype(np.float32)
    tactile = rng.normal(size=(11, 20)).astype(np.float32)
    raw = {
        "observation.images.camera_top": image,
        "observation.state": state,
        "observation.tactile": tactile,
        "action": rng.random((50, 8)).astype(np.float32),
    }
    trained = data_loader.transform_dataset([copy.deepcopy(raw)], dc)[0]
    original = data_loader.transform_dataset([copy.deepcopy(raw)], baseline_dc)[0]
    for key in original:
        if key != "tactile":
            jax.tree.map(np.testing.assert_array_equal, original[key], trained[key])
    assert not np.allclose(original["tactile"], trained["tactile"])

    # Compare against an ordinary baseline sample whose raw sensor values are
    # zero, rather than hard-coding a zero in normalized coordinates.
    zero_raw = {**copy.deepcopy(raw), "observation.tactile": np.zeros((11, 20), np.float32)}
    expected = data_loader.transform_dataset([zero_raw], baseline_dc)[0]
    np.testing.assert_array_equal(trained["tactile"], expected["tactile"])
    assert trained["tactile"].shape == (11, 9)
    assert not np.allclose(trained["tactile"], 0)

    # Exercise create_trained_policy's actual transform assembly, replacing
    # only checkpoint/model I/O and the heavyweight policy executor.
    monkeypatch.setattr(policy_config._model, "restore_params", lambda *_, **__: {})  # noqa: SLF001
    monkeypatch.setattr(type(control.model), "load", lambda *_, **__: object())

    def capture_policy(_model, *, transforms, **_kwargs):
        return _transforms.compose(transforms)

    monkeypatch.setattr(policy_config._policy, "Policy", capture_policy)  # noqa: SLF001
    serving_transform = policy_config.create_trained_policy(control, tmp_path, norm_stats=norm_stats)
    client = {"images": {"camera_top": image}, "state": state.copy()}
    if client_channels is not None:
        # Even invalid sensor numbers must never reach the control encoder.
        client["tactile"] = np.full((11, client_channels), np.nan, dtype=np.float32)
    served = serving_transform(client)
    for key in served:
        jax.tree.map(np.testing.assert_array_equal, trained[key], served[key])
    assert np.isfinite(served["tactile"]).all()

    encoder = DynamicTactileEncoder(
        per_finger_dim=3,
        hidden_dim=control.model.dynamic_hidden_dim,
        target_width=1024,
        num_fingers=3,
        history_len=11,
        history_stride=5,
        rngs=nnx.Rngs(0),
    )
    tokens = encoder(served["tactile"].reshape(1, 11, 3, 3))
    assert tokens.shape == (1, 3, 1024)
    assert np.isfinite(tokens).all()
