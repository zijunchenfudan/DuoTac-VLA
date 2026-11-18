"""Shared-encoder future force flow: gradients, causality, and inference contract."""
# ruff: noqa: SLF001 -- Tests intentionally exercise the model's internal loss paths.

import dataclasses

import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from openpi.models import duotac_vla_config
from openpi.models import gemma
from openpi.models import model as model_lib
from openpi.models.pi0 import DynamicTactileEncoder
from openpi.models.pi0 import Pi0
from openpi.models.pi0 import make_attn_mask


class SmallForceModel(model_lib.BaseModel):
    """Real Gemma attention/cache with a tiny state prefix instead of SigLIP."""

    _reshape_to_per_finger = Pi0._reshape_to_per_finger
    _prepare_tactile_input = Pi0._prepare_tactile_input
    _encode_dynamic_route = Pi0._encode_dynamic_route
    embed_suffix = Pi0.embed_suffix
    embed_future_force_suffix = Pi0.embed_future_force_suffix
    _run_cached_suffix = Pi0._run_cached_suffix
    predict_future_force_velocity = Pi0.predict_future_force_velocity
    _future_force_flow_loss = Pi0._future_force_flow_loss
    compute_loss = Pi0.compute_loss
    compute_loss_with_metrics = Pi0.compute_loss_with_metrics
    sample_actions = Pi0.sample_actions

    def __init__(self):
        self.config = duotac_vla_config.DuoTacVLAConfig(
            pi05=True,
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            dynamic_history_len=11,
            dynamic_history_stride=5,
            dynamic_hidden_dim=8,
            future_tactile_prediction_mode="force_flow",
            future_tactile_loss_weight=0.01,
        )
        super().__init__(self.config.action_dim, self.config.action_horizon, self.config.max_token_len)
        self.pi05 = True
        rngs = nnx.Rngs(123)
        small = dataclasses.replace(gemma.get_config("dummy"), depth=2)
        llm = nnx_bridge.ToNNX(gemma.Module(configs=[small, small], embed_dtype="float32", adarms=True))
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True])
        # Simulate the nonzero adaptive residual gates of a pretrained expert;
        # zero-initialized gates would hide all context gradients at step zero.
        state = nnx.state(llm)
        for path, variable in state.flat_state().items():
            if path[-1] == "bias" and variable.value.shape[-1] == 3 * small.width:
                variable.value = variable.value.at[..., 2 * small.width :].set(1.0)
        nnx.update(llm, state)
        self.PaliGemma = nnx.Dict(llm=llm)
        self.prefix_proj = nnx.Linear(32, small.width, rngs=rngs)
        self.action_in_proj = nnx.Linear(32, small.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(small.width, 32, rngs=rngs)
        self.time_mlp_in = nnx.Linear(small.width, small.width, rngs=rngs)
        self.time_mlp_out = nnx.Linear(small.width, small.width, rngs=rngs)
        self.dynamic_tactile_encoder = DynamicTactileEncoder(
            3,
            8,
            small.width,
            history_len=11,
            history_stride=5,
            rngs=rngs,
        )
        self.future_force_out_proj = nnx.Linear(small.width, 33, rngs=rngs)

    def embed_prefix(self, observation):
        tokens = self.prefix_proj(observation.state)[:, None]
        return tokens, jnp.ones(tokens.shape[:2], dtype=bool), jnp.zeros(1, dtype=bool)

    def force_loss(self, observation):
        tokens, mask, ar = self.embed_prefix(observation)
        _, cache = self.PaliGemma.llm(
            [tokens, None],
            mask=make_attn_mask(mask, ar),
            positions=jnp.cumsum(mask, axis=1) - 1,
        )
        return self._future_force_flow_loss(jax.random.key(45), observation, mask, cache)[0].mean()


@pytest.fixture(scope="module")
def small_model():
    return SmallForceModel()


@pytest.fixture(scope="module")
def observation():
    return model_lib.Observation(
        images={k: jnp.zeros((1, 224, 224, 3)) for k in model_lib.IMAGE_KEYS},
        image_masks={k: jnp.ones(1, dtype=bool) for k in model_lib.IMAGE_KEYS},
        state=jax.random.normal(jax.random.key(1), (1, 32)),
        tactile=jax.random.normal(jax.random.key(2), (1, 11, 9)),
        future_tactile=jax.random.normal(jax.random.key(3), (1, 11, 9)),
        future_tactile_mask=jnp.ones((1, 11), dtype=bool),
    )


def test_full_encoder_is_shared_and_history_queries_cannot_read_future(small_model, observation):
    noisy = observation.future_tactile
    tokens, mask, ar, _ = small_model.embed_future_force_suffix(observation, noisy, jnp.array([0.4]))
    assert tokens.shape == (1, 6, 64)
    np.testing.assert_allclose(tokens[:, :3], small_model._encode_dynamic_route(observation.tactile))
    np.testing.assert_allclose(tokens[:, 3:], small_model._encode_dynamic_route(noisy))
    attention = make_attn_mask(mask, ar)
    assert not attention[:, :3, 3:].any()
    assert attention[:, 3:, :].all()
    roots = set(nnx.state(small_model).to_pure_dict())
    assert {r for r in roots if "encoder" in r} == {"dynamic_tactile_encoder"}


def test_force_loss_backpropagates_through_history_and_shared_encoder(small_model, observation):
    @nnx.jit
    def evaluate(model):
        return nnx.value_and_grad(lambda m: m.force_loss(observation))(model)

    loss, grads = evaluate(small_model)
    assert jnp.isfinite(loss)
    assert loss > 0
    for value in jax.tree.leaves(grads["dynamic_tactile_encoder"]):
        assert jnp.isfinite(value).all()
        assert jnp.linalg.norm(value) > 0
    assert jnp.linalg.norm(grads["prefix_proj"]["kernel"].value) > 0
    assert jnp.linalg.norm(grads["future_force_out_proj"]["kernel"].value) > 0
    # Every time slot of the one shared input kernel gets an auxiliary gradient.
    kernel = grads["dynamic_tactile_encoder"]["linear_in"]["kernel"].value.reshape(11, 3, -1)
    assert jnp.all(jnp.linalg.norm(kernel, axis=(1, 2)) > 0)
    history_grad = jax.grad(lambda h: small_model.force_loss(dataclasses.replace(observation, tactile=h)))(
        observation.tactile
    )
    assert jnp.all(jnp.linalg.norm(history_grad, axis=-1) > 0)


def test_force_loss_masks_tail_values_before_shared_encoder(small_model, observation):
    partial = dataclasses.replace(observation, future_tactile_mask=jnp.arange(11)[None] < 4)
    replaced = dataclasses.replace(partial, future_tactile=partial.future_tactile.at[:, 4:].set(1e6))
    np.testing.assert_array_equal(small_model.force_loss(partial), small_model.force_loss(replaced))
    empty = dataclasses.replace(observation, future_tactile_mask=jnp.zeros((1, 11), dtype=bool))
    assert float(small_model.force_loss(empty)) == 0
    with pytest.raises(ValueError, match="required"):
        small_model.force_loss(dataclasses.replace(observation, future_tactile=None))


def test_future_targets_do_not_condition_actions_or_inference(small_model, observation):
    actions = jax.random.normal(jax.random.key(4), (1, 50, 32))
    changed = dataclasses.replace(observation, future_tactile=observation.future_tactile + 10)

    @nnx.jit
    def evaluate(model, obs):
        return model.compute_loss_with_metrics(jax.random.key(5), obs, actions)

    loss, metrics = evaluate(small_model, observation)
    _, other = evaluate(small_model, changed)
    np.testing.assert_array_equal(metrics["action_loss"], other["action_loss"])
    assert not np.isclose(metrics["future_force_loss"], other["future_force_loss"])
    np.testing.assert_allclose(loss.mean(), metrics["action_loss"] + 0.01 * metrics["future_force_loss"], rtol=1e-6)

    @nnx.jit
    def sample(model, obs):
        return model.sample_actions(jax.random.key(6), obs, num_steps=1, noise=actions)

    no_targets = dataclasses.replace(observation, future_tactile=None, future_tactile_mask=None)
    prediction = sample(small_model, no_targets)
    assert prediction.shape == (1, 50, 32)
    assert jnp.isfinite(prediction).all()
    np.testing.assert_array_equal(prediction, sample(small_model, changed))


def test_auxiliary_gradient_updates_the_same_encoder(small_model, observation):
    model = nnx.clone(small_model)
    before = np.asarray(model.dynamic_tactile_encoder.linear_in.kernel.value).copy()
    optimizer = nnx.Optimizer(model, optax.adam(1e-3))
    _, grads = nnx.value_and_grad(lambda m: m.force_loss(observation))(model)
    optimizer.update(grads)
    after = np.asarray(model.dynamic_tactile_encoder.linear_in.kernel.value)
    assert np.isfinite(after).all()
    assert not np.array_equal(before, after)


def test_training_step_reports_separate_losses_and_updates_encoder(small_model, observation):
    from openpi.training import config as training_config
    from openpi.training.utils import TrainState
    from scripts import train

    cfg = training_config.get_config("egg_encoder_future_force")
    model = nnx.clone(small_model)
    graph, params = nnx.split(model)
    tx = optax.adam(1e-3)
    state = TrainState(
        step=jnp.array(0),
        params=params,
        model_def=graph,
        opt_state=tx.init(params.filter(cfg.trainable_filter)),
        tx=tx,
        ema_decay=None,
    )
    actions = jax.random.normal(jax.random.key(4), (1, 50, 32))
    run = jax.jit(lambda state: train.train_step(cfg, jax.random.key(7), state, (observation, actions)))
    updated, metrics = run(state)
    assert int(updated.step) == 1
    assert {"loss", "action_loss", "future_force_loss", "future_force_valid_fraction"} <= set(metrics)
    assert all(np.isfinite(value) for value in metrics.values())
    np.testing.assert_allclose(metrics["loss"], metrics["action_loss"] + 0.01 * metrics["future_force_loss"], rtol=1e-6)
    assert not np.array_equal(
        state.params["dynamic_tactile_encoder"]["linear_in"]["kernel"].value,
        updated.params["dynamic_tactile_encoder"]["linear_in"]["kernel"].value,
    )
