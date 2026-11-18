import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import openpi.models.duotac_vla_config as _duotac_config
from openpi.models.pi0 import DynamicTactileEncoder
from openpi.models.pi0 import Pi0


def test_duotac_route_selection():
    expected = {
        _duotac_config.TactileMode.NONE: (False, False),
        _duotac_config.TactileMode.DYNAMIC: (True, True),
        _duotac_config.TactileMode.DUAL: (True, True),
    }

    for mode, routes in expected.items():
        config = _duotac_config.DuoTacVLAConfig(tactile_mode=mode)
        assert (config.use_tactile, config.use_dynamic_route) == routes


def test_dynamic_encoder_is_only_created_for_dynamic_routes():
    common = {
        "pi05": True,
        "paligemma_variant": "dummy",
        "action_expert_variant": "dummy",
        "dynamic_history_len": 15,
    }

    none_model = nnx.eval_shape(
        _duotac_config.DuoTacVLAConfig(tactile_mode=_duotac_config.TactileMode.NONE, **common).create,
        jax.random.key(0),
    )
    dynamic_model = nnx.eval_shape(
        _duotac_config.DuoTacVLAConfig(tactile_mode=_duotac_config.TactileMode.DYNAMIC, **common).create,
        jax.random.key(1),
    )
    dual_model = nnx.eval_shape(
        _duotac_config.DuoTacVLAConfig(tactile_mode=_duotac_config.TactileMode.DUAL, **common).create,
        jax.random.key(2),
    )

    assert not hasattr(none_model, "dynamic_tactile_encoder")
    assert hasattr(dynamic_model, "dynamic_tactile_encoder")
    assert hasattr(dual_model, "dynamic_tactile_encoder")
    encoder = dynamic_model.dynamic_tactile_encoder
    assert encoder.per_finger_dim == 3
    assert encoder.num_fingers == 3
    assert encoder.history_len == 15
    assert encoder.linear_in.in_features == 45
    assert encoder.linear_in.out_features == 256
    assert encoder.finger_identity_emb.num_embeddings == 3
    assert encoder.linear_out.out_features == 64


@pytest.mark.parametrize(("history_len", "history_stride"), [(1, 1), (15, 1), (11, 5)])
@pytest.mark.parametrize("num_fingers", [3, 6])
def test_tactile_history_affects_only_its_finger_and_receives_gradients(history_len, history_stride, num_fingers):
    encoder = DynamicTactileEncoder(
        per_finger_dim=3,
        hidden_dim=8,
        target_width=16,
        num_fingers=num_fingers,
        history_len=history_len,
        history_stride=history_stride,
        rngs=nnx.Rngs(0),
    )
    history = jax.random.normal(jax.random.key(1), (2, history_len, num_fingers, 3))
    tokens = encoder(history)
    assert tokens.shape == (2, num_fingers, 16)

    # Change the oldest frame of only the thumb; other fingers must not get mixed in.
    changed = encoder(history.at[:, 0, 0].add(1))
    assert not jnp.allclose(changed[:, 0], tokens[:, 0])
    np.testing.assert_array_equal(changed[:, 1:], tokens[:, 1:])
    if history_len > 1:
        assert not jnp.allclose(encoder(history[:, ::-1]), tokens)

    input_grads = jax.grad(lambda x: jnp.mean(jnp.square(encoder(x))))(history)
    assert jnp.all(jnp.isfinite(input_grads))
    # Every sampled history point, including the oldest, has a nonzero gradient.
    assert jnp.all(jnp.linalg.norm(input_grads, axis=-1) > 0)

    _, grads = nnx.value_and_grad(lambda model: jnp.mean(jnp.square(model(history))))(encoder)
    params = nnx.state(encoder, nnx.Param)
    tx = optax.adam(1e-3)
    updates, _ = tx.update(grads, tx.init(params), params)
    updated = optax.apply_updates(params, updates)
    for before, after in zip(jax.tree.leaves(params), jax.tree.leaves(updated), strict=True):
        assert jnp.all(jnp.isfinite(after))
        assert not jnp.array_equal(before, after)


def test_tactile_encoder_preserves_chronological_force_order():
    encoder = DynamicTactileEncoder(3, 1, 1, history_len=15, rngs=nnx.Rngs(0))
    # Select Fx at the oldest frame and Fz at the newest frame using known weights.
    encoder.linear_in.kernel.value = jnp.zeros((45, 1)).at[0, 0].set(1).at[44, 0].set(2)
    encoder.linear_in.bias.value = jnp.zeros((1,))
    encoder.linear_out.kernel.value = jnp.ones((1, 1))
    encoder.linear_out.bias.value = jnp.zeros((1,))
    encoder.finger_identity_emb.embedding.value = jnp.zeros((3, 1))
    history = jnp.arange(15 * 3 * 3, dtype=jnp.float32).reshape(1, 15, 3, 3) / 100
    expected = nnx.silu(history[:, 0, :, 0] + 2 * history[:, -1, :, 2])
    np.testing.assert_allclose(encoder(history)[..., 0], expected, rtol=1e-6)


@pytest.mark.parametrize(("history_len", "history_stride"), [(1, 1), (15, 1), (11, 5)])
def test_encode_frames_is_causal_and_pads_episode_start(history_len, history_stride):
    encoder = DynamicTactileEncoder(3, 8, 16, history_len=history_len, history_stride=history_stride, rngs=nnx.Rngs(0))
    span = (history_len - 1) * history_stride + 1
    sequence = jax.random.normal(jax.random.key(1), (2, max(18, span + 3), 3, 3))
    tokens = encoder.encode_frames(sequence)
    np.testing.assert_allclose(tokens[:, 0], encoder(jnp.repeat(sequence[:, :1], history_len, axis=1)))
    np.testing.assert_allclose(tokens[:, -1], encoder(sequence[:, -span::history_stride]))
    changed = encoder.encode_frames(sequence.at[:, -1].add(10))
    np.testing.assert_array_equal(tokens[:, :-1], changed[:, :-1])


def test_sparse_history_requires_nonzero_stride_and_disables_dense_future_targets():
    with pytest.raises(ValueError, match="history_stride must be >= 1"):
        DynamicTactileEncoder(3, 8, 16, history_stride=0, rngs=nnx.Rngs(0))
    with pytest.raises(ValueError, match="dynamic_history_stride must be >= 1"):
        _duotac_config.DuoTacVLAConfig(dynamic_history_stride=0)
    with pytest.raises(ValueError, match="Future tactile prediction requires"):
        _duotac_config.DuoTacVLAConfig(dynamic_history_len=11, dynamic_history_stride=5)


def test_tactile_encoder_rejects_missing_history():
    encoder = DynamicTactileEncoder(3, 8, 16, history_len=15, rngs=nnx.Rngs(0))
    with pytest.raises(ValueError, match="Expected H=15"):
        encoder(jnp.ones((2, 1, 3, 3)))


@pytest.mark.parametrize("history_len", [1, 15])
def test_future_tactile_target_uses_history_without_backpropagating_into_it(history_len):
    class TactileLossModel(nnx.Module):
        _reshape_to_per_finger = Pi0._reshape_to_per_finger  # noqa: SLF001
        _prepare_tactile_input = Pi0._prepare_tactile_input  # noqa: SLF001
        loss = Pi0._future_tactile_representation_loss  # noqa: SLF001

        def __init__(self):
            self.config = _duotac_config.DuoTacVLAConfig(dynamic_history_len=history_len, future_tactile_repr_dim=4)
            rngs = nnx.Rngs(0)
            self.dynamic_tactile_encoder = DynamicTactileEncoder(3, 8, 16, history_len=history_len, rngs=rngs)
            self.future_tactile_pred_head = nnx.Linear(16, 4, rngs=rngs)

    model = TactileLossModel()
    hidden = jax.random.normal(jax.random.key(1), (2, 5, 16))
    history = jax.random.normal(jax.random.key(2), (2, history_len, 9))
    future = jax.random.normal(jax.random.key(3), (2, 1, 9))
    loss = model.loss(hidden, history, future)
    assert loss.shape == (2, 1)
    assert jnp.all(jnp.isfinite(loss))
    assert not jnp.allclose(loss, model.loss(hidden, history, future + 1))
    if history_len > 1:
        assert not jnp.allclose(loss, model.loss(hidden, history.at[:, -1].add(1), future))
        # The oldest frame falls out of the window ending at t+1.
        np.testing.assert_array_equal(loss, model.loss(hidden, history.at[:, 0].add(1), future))
    history_grad, future_grad = jax.grad(lambda h, f: jnp.mean(model.loss(hidden, h, f)), argnums=(0, 1))(
        history, future
    )
    np.testing.assert_array_equal(history_grad, 0)
    np.testing.assert_array_equal(future_grad, 0)


def test_primary_fingers_drop_proximity_by_default():
    config = _duotac_config.DuoTacVLAConfig(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy")
    assert config.tactile_finger_indices == (0, 1, 2)
    assert config.tactile_drop_proximity
    assert config.tactile_num_fingers == 3
    assert config.tactile_per_finger_dim == 3
    assert config.tactile_dim == 9
    assert config.tactile_kept_raw_indices() == (0, 1, 2, 4, 5, 6, 8, 9, 10)


def _dual_arm_config(**overrides):
    """双臂配置：每臂 3 指 × Fx Fy Fz = 9 维，臂优先拼成 18 维、6 个 token。"""
    kwargs = dict(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        tactile_num_arms=2,
    )
    kwargs.update(overrides)
    return _duotac_config.DuoTacVLAConfig(**kwargs)


def test_dual_arm_dimensions():
    config = _dual_arm_config()
    assert config.tactile_num_fingers == 3
    assert config.tactile_per_finger_dim == 3
    assert config.tactile_total_fingers == 6
    assert config.tactile_dim_per_arm == 9
    assert config.tactile_dim == 18
    assert config.tactile_kept_raw_indices() == (
        0,
        1,
        2,
        4,
        5,
        6,
        8,
        9,
        10,
        20,
        21,
        22,
        24,
        25,
        26,
        28,
        29,
        30,
    )


def test_extra_fingers_or_proximity_are_rejected():
    with pytest.raises(ValueError, match="3 tokens per arm"):
        _dual_arm_config(
            tactile_drop_proximity=False,
            tactile_finger_indices=(0, 1, 2, 3, 4),
            tactile_dim=40,
        )
