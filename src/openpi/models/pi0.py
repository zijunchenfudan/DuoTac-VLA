import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)

class DynamicTactileEncoder(nnx.Module):
    """Map each finger's tactile history to one action-expert token.

    Input is ``[B, H, F, D]``, ordered oldest to newest. Each finger's ``H * D``
    values go through a shared MLP, then its own identity embedding is added.
    DuoTac keeps thumb, index, and middle finger force, so a single arm is
    ``F=3``, ``D=3`` (Fx, Fy, Fz).

    Dual-arm inputs are flattened arm-major, and ``num_fingers`` is the total
    across arms. The identity table therefore distinguishes a left thumb from
    a right thumb.
    """

    def __init__(
        self,
        per_finger_dim: int,
        hidden_dim: int,
        target_width: int,
        num_fingers: int = 3,
        *,
        history_len: int = 1,
        history_stride: int = 1,
        rngs: nnx.Rngs,
    ):
        if history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {history_len}")
        if history_stride < 1:
            raise ValueError(f"history_stride must be >= 1, got {history_stride}")
        self.target_width = target_width
        self.num_fingers = num_fingers
        self.per_finger_dim = per_finger_dim
        self.history_len = history_len
        self.history_stride = history_stride

        self.linear_in = nnx.Linear(history_len * per_finger_dim, hidden_dim, rngs=rngs)
        self.linear_out = nnx.Linear(hidden_dim, target_width, rngs=rngs)
        self.finger_identity_emb = nnx.Embed(
            num_embeddings=num_fingers,
            features=target_width,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """x: [B, H, F, D]. Returns [B, F, target_width] using every frame."""
        if x.ndim != 4:
            raise ValueError(f"DynamicTactileEncoder expects 4D input [B, H, F, D], got ndim={x.ndim}.")
        batch_size, history, num_fingers, per_finger_dim = x.shape
        if history != self.history_len:
            raise ValueError(
                f"Expected H={self.history_len} tactile samples at stride={self.history_stride} "
                f"dataset frames ordered oldest to newest, got {history}. "
                "At inference, supply a history buffer and left-pad episode starts with the first frame."
            )
        if num_fingers != self.num_fingers:
            raise ValueError(f"Expected F={self.num_fingers} fingers, got {num_fingers}")
        if per_finger_dim != self.per_finger_dim:
            raise ValueError(f"Expected D={self.per_finger_dim} channels, got {per_finger_dim}")

        # Keep each finger's forces together, with time increasing inside its vector.
        history_features = x.transpose(0, 2, 1, 3).reshape(batch_size, num_fingers, history * per_finger_dim)
        tokens = self._mlp(history_features)
        finger_pe = self.finger_identity_emb(jnp.arange(num_fingers)).astype(tokens.dtype)
        return tokens + finger_pe[None, :, :]

    def _mlp(self, x: jax.Array) -> jax.Array:
        """x: [..., H * D] → [..., W]."""
        x = self.linear_in(x)
        x = nnx.silu(x)
        return self.linear_out(x)

    def encode_frames(self, x: jax.Array) -> jax.Array:
        """Encode each strided history window from dense [B, T, F, D] inputs.

        Before the first available frame, repeat that frame as episode-start padding.
        With history_len=1, this is independent single-frame encoding.
        """
        if x.ndim != 4:
            raise ValueError(f"encode_frames expects [B, T, F, D], got {x.shape}")
        batch_size, time_steps, num_fingers, per_finger_dim = x.shape
        if self.num_fingers != num_fingers:
            raise ValueError(f"Expected F={self.num_fingers} fingers, got {num_fingers}")
        if self.per_finger_dim != per_finger_dim:
            raise ValueError(f"Expected D={self.per_finger_dim} channels, got {per_finger_dim}")
        indices = jnp.maximum(
            jnp.arange(time_steps)[:, None]
            + jnp.arange(1 - self.history_len, 1)[None, :] * self.history_stride,
            0,
        )
        windows = x[:, indices].reshape(batch_size * time_steps, self.history_len, num_fingers, per_finger_dim)
        return self(windows).reshape(batch_size, time_steps, num_fingers, self.target_width)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.config = config
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # Per-finger tactile history tokens for the action expert.
        # Each arm contributes 3 tokens: thumb, index, and middle, each Fx, Fy, Fz.
        self.tactile_mode = config.tactile_mode
        pfD = config.tactile_per_finger_dim
        nF = config.tactile_total_fingers
        hD = config.dynamic_hidden_dim
        W_ae = action_expert_config.width

        if config.use_dynamic_route:
            self.dynamic_tactile_encoder = DynamicTactileEncoder(
                per_finger_dim=pfD,
                hidden_dim=hD,
                target_width=W_ae,
                num_fingers=nF,
                history_len=config.dynamic_history_len,
                history_stride=config.dynamic_history_stride,
                rngs=rngs,
            )
        if config.use_future_force_prediction:
            # One shared encoder handles clean history and noisy future forces.
            # Each finger token decodes all H three-axis force velocities.
            self.future_force_out_proj = nnx.Linear(W_ae, config.dynamic_history_len * pfD, rngs=rngs)
        elif config.use_future_tactile_prediction:
            if config.future_tactile_repr_dim > W_ae:
                raise ValueError(
                    f"future_tactile_repr_dim ({config.future_tactile_repr_dim}) "
                    f"cannot exceed Action Expert width ({W_ae})."
                )
            # Each action-token hidden state predicts the next tactile latent for every finger.
            # Finger identity is injected before this shared projection.
            self.future_tactile_pred_head = nnx.Linear(
                W_ae, config.future_tactile_repr_dim, rngs=rngs
            )

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    def _reshape_to_per_finger(self, tactile):
        """Reshape a flat tactile tensor into per-finger form.

        Input:
            [B, tactile_dim]           -> [B, 1, total_fingers, per_finger_dim]
            [B, H, tactile_dim]        -> [B, H, total_fingers, per_finger_dim]

        The return value is always 4D: [B, H, F, D]. H=1 means current frame only.

        触觉输入按臂优先布局。每臂 9 维 = 拇指、食指、中指的 Fx Fy Fz，
        对应 3 个 token。双臂 18 维，token 顺序为
        [臂0拇指, 臂0食指, 臂0中指, 臂1拇指, 臂1食指, 臂1中指]。
        """
        nF = self.config.tactile_total_fingers
        pfD = self.config.tactile_per_finger_dim

        if tactile.ndim == 2:
            B = tactile.shape[0]
            return tactile.reshape(B, 1, nF, pfD)
        elif tactile.ndim == 3:
            B, H, _ = tactile.shape
            return tactile.reshape(B, H, nF, pfD)
        else:
            raise ValueError(
                f"Unexpected tactile shape: {tactile.shape}, "
                f"expected [B, {nF * pfD}] or [B, H, {nF * pfD}]"
            )

    def _prepare_tactile_input(self, tactile):
        """Always returns 4D [B, H, F, D].
        H=1 case explicitly preserves the H dim so the encoder always sees 4D.
        """
        reshaped = self._reshape_to_per_finger(tactile)   # [B, H, F, D] from your existing helper
        return reshaped   # never strip H, even when H==1

    def _encode_dynamic_route(self, tactile):
        """Encode tactile history as dynamic-route Action Expert tokens."""
        x = self._prepare_tactile_input(tactile)
        return self.dynamic_tactile_encoder(x)

    def _future_tactile_representation_loss(
        self, action_hidden: jax.Array, tactile: jax.Array, future_tactile: jax.Array
    ) -> jax.Array:
        """Cosine loss for next-step per-finger tactile representations.

        The first action token predicts the history representation ending at ``t+1``.
        The target shifts the current history by one frame and appends the future
        frame. It reuses the dynamic encoder with stop-gradient.
        """
        future = self._prepare_tactile_input(future_tactile)
        if future.shape[1] != 1:
            raise ValueError(
                f"Expected exactly one future tactile frame, got {future.shape[1]}"
            )

        history = self._prepare_tactile_input(tactile)
        next_history = jnp.concatenate([history[:, 1:], future], axis=1)
        target = self.dynamic_tactile_encoder(next_history)[:, None]
        target = jax.lax.stop_gradient(target[..., : self.config.future_tactile_repr_dim])

        num_fingers = self.config.tactile_total_fingers
        finger_pe = self.dynamic_tactile_encoder.finger_identity_emb(
            jnp.arange(num_fingers)
        ).astype(action_hidden.dtype)
        pred_input = action_hidden[:, :1, None, :] + finger_pe[None, None, :, :]
        pred = self.future_tactile_pred_head(pred_input)

        eps = jnp.asarray(1e-6, dtype=jnp.float32)
        pred = pred.astype(jnp.float32)
        target = target.astype(jnp.float32)
        pred = pred / jnp.maximum(jnp.linalg.norm(pred, axis=-1, keepdims=True), eps)
        target = target / jnp.maximum(jnp.linalg.norm(target, axis=-1, keepdims=True), eps)
        per_finger_loss = 1.0 - jnp.sum(pred * target, axis=-1)
        return jnp.mean(per_finger_loss, axis=-1)

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        # ---- Dynamic tactile tokens ----
        if self.config.use_dynamic_route and obs.tactile is not None:
            tactile_tokens = self._encode_dynamic_route(obs.tactile)
            T_tac = tactile_tokens.shape[1]
            tokens.append(tactile_tokens)
            input_mask.append(jnp.ones((obs.state.shape[0], T_tac), dtype=jnp.bool_))

            if len(ar_mask) == 0:
                ar_mask += [True] + [False] * (T_tac - 1)
            else:
                ar_mask += [False] * T_tac

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    def embed_future_force_suffix(self, observation, noisy_future, timestep):
        """Three history conditions + three future queries, using the SAME encoder.

        Future queries can read current conditions and one another. History
        queries cannot read future queries. No action tokens enter this pass.
        """
        history = self._encode_dynamic_route(observation.tactile)
        future = self._encode_dynamic_route(noisy_future)
        tokens = jnp.concatenate([history, future], axis=1)
        mask = jnp.ones(tokens.shape[:2], dtype=jnp.bool_)
        n = self.config.tactile_total_fingers
        ar = jnp.asarray([True] + [False] * (n - 1) + [True] + [False] * (n - 1))
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        cond = nnx.swish(self.time_mlp_out(nnx.swish(self.time_mlp_in(time_emb))))
        return tokens, mask, ar, cond

    def _run_cached_suffix(self, prefix_mask, kv_cache, suffix):
        tokens, mask, ar, cond = suffix
        context_mask = jnp.broadcast_to(
            prefix_mask[:, None, :], (tokens.shape[0], tokens.shape[1], prefix_mask.shape[1])
        )
        full_mask = jnp.concatenate([context_mask, make_attn_mask(mask, ar)], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(mask, axis=-1) - 1
        (_, hidden), _ = self.PaliGemma.llm(
            [None, tokens],
            mask=full_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, cond],
        )
        return hidden

    def predict_future_force_velocity(self, observation, noisy_future, timestep, prefix_mask, kv_cache):
        """Return [B,H,9] normalized force velocities, not encoder-space targets."""
        hidden = self._run_cached_suffix(
            prefix_mask, kv_cache, self.embed_future_force_suffix(observation, noisy_future, timestep)
        )
        fingers = self.config.tactile_total_fingers
        velocity = self.future_force_out_proj(hidden[:, -fingers:])
        batch = velocity.shape[0]
        return (
            velocity.reshape(batch, fingers, self.config.dynamic_history_len, self.config.tactile_per_finger_dim)
            .transpose(0, 2, 1, 3)
            .reshape(batch, self.config.dynamic_history_len, self.config.tactile_dim)
        )

    def _future_force_flow_loss(self, rng, observation, prefix_mask, kv_cache):
        if observation.future_tactile is None:
            raise ValueError("future_tactile is required for future force flow training")
        expected = (observation.state.shape[0], self.config.dynamic_history_len, self.config.tactile_dim)
        if observation.future_tactile.shape != expected:
            raise ValueError(f"Expected future_tactile shape {expected}, got {observation.future_tactile.shape}")
        valid = observation.future_tactile_mask
        if valid is None:
            valid = jnp.ones(expected[:2], dtype=jnp.bool_)
        if valid.shape != expected[:2]:
            raise ValueError("future_tactile_mask must have shape [B,H]")
        valid = valid.astype(jnp.bool_)
        # Invalid tail values must not enter the joint per-finger encoder, even
        # though their own errors are masked out below.
        clean = jnp.where(valid[..., None], observation.future_tactile, 0.0)
        noise_rng, time_rng = jax.random.split(rng)
        noise = jax.random.normal(noise_rng, expected)
        time = jax.random.beta(time_rng, 1.5, 1, (expected[0],)) * 0.999 + 0.001
        noisy = time[:, None, None] * noise + (1 - time[:, None, None]) * clean
        noisy = jnp.where(valid[..., None], noisy, 0.0)
        target = noise - clean
        velocity = self.predict_future_force_velocity(observation, noisy, time, prefix_mask, kv_cache)
        error = jnp.where(valid[..., None], jnp.square(velocity.astype(jnp.float32) - target), 0.0)
        counts = jnp.sum(valid, axis=-1) * self.config.tactile_dim
        loss = jnp.sum(error, axis=(-2, -1)) / jnp.maximum(counts, 1)
        return loss, valid

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        return self.compute_loss_with_metrics(rng, observation, actions, train=train)[0]

    def compute_loss_with_metrics(self, rng, observation, actions, *, train: bool = False):
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        if self.config.use_future_force_prediction:
            # Cache current visual-language context ONCE, with gradients intact.
            # The action pass sees no future targets, even during training.
            _, kv_cache = self.PaliGemma.llm(
                [prefix_tokens, None],
                mask=make_attn_mask(prefix_mask, prefix_ar_mask),
                positions=jnp.cumsum(prefix_mask, axis=1) - 1,
            )
            suffix_out = self._run_cached_suffix(
                prefix_mask, kv_cache, (suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond)
            )
        else:
            input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
            ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
            attn_mask = make_attn_mask(input_mask, ar_mask)
            positions = jnp.cumsum(input_mask, axis=1) - 1
            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions,
                adarms_cond=[None, adarms_cond],
            )
        action_hidden = suffix_out[:, -self.action_horizon :]
        v_t = self.action_out_proj(action_hidden)

        action_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        metrics = {"action_loss": jnp.mean(action_loss)}
        if self.config.use_future_force_prediction:
            tactile_loss, valid = self._future_force_flow_loss(
                jax.random.fold_in(rng, 0x544143), observation, prefix_mask, kv_cache
            )
            metrics["future_force_loss"] = jnp.mean(tactile_loss)
            metrics["future_force_valid_fraction"] = jnp.mean(valid)
            loss = action_loss + self.config.future_tactile_loss_weight * tactile_loss[:, None]
            return loss, metrics
        if self.config.use_future_tactile_prediction:
            if observation.future_tactile is None:
                raise ValueError(
                    "future_tactile is required when predict_future_tactile=True."
                )
            tactile_loss = self._future_tactile_representation_loss(
                action_hidden, observation.tactile, observation.future_tactile
            )
            action_loss = action_loss + self.config.future_tactile_loss_weight * tactile_loss
        return action_loss, metrics

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        rtc_prev_chunk: at.Float[at.Array, "b ah ad"] | None = None,
        rtc_weights: at.Float[at.Array, "ah"] | None = None,
        rtc_max_guidance_weight: float = 10.0,
    ) -> _model.Actions:
        """Real-Time Chunking (RTC)：当 rtc_prev_chunk 给出时，在去噪的每一步把样本朝
        上一段 chunk 的未执行部分拉，消掉重规划接缝处的跳变。

        算法照搬 LeRobot 的 RTCProcessor.denoise_step（其源头是 Physical Intelligence
        的 real-time-chunking-kinetix）：
            x1_t = x_t - t * v_t                 对干净样本的估计
            err  = (prev_chunk - x1_t) * w       w 由 prefix attention schedule 给出
            correction = (d x1_t / d x_t)^T err  用 VJP 算
            v_t <- v_t - guidance_weight * correction
        rtc_weights 是长度 ah 的权重向量，调用方按 schedule 算好传进来（见
        openpi.policies.rtc_utils.get_prefix_weights），这样 schedule / inference_delay /
        execution_horizon 都不进 jit 的静态参数。
        """
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def velocity(x_t, time):
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            return self.action_out_proj(suffix_out[:, -self.action_horizon :])

        def step(carry):
            x_t, time = carry
            if rtc_prev_chunk is None:
                v_t = velocity(x_t, time)
            else:
                # 需要 d x1_t / d x_t，所以走 vjp：一次前向 + 一次反向。
                def _x1(x):
                    v = velocity(x, time)
                    return x - time * v, v

                x1_t, vjp_fn, v_t = jax.vjp(_x1, x_t, has_aux=True)
                w = jnp.ones(self.action_horizon) if rtc_weights is None else rtc_weights
                err = (rtc_prev_chunk - x1_t) * w[None, :, None]
                (correction,) = vjp_fn(err)

                # guidance_weight 的形式同 LeRobot：tau = 1 - time。
                # time 在 RTC 路径下是 python float，必须先转成 jnp，否则 tau=0 时
                # (1-tau)/tau 会直接抛 Python 的 ZeroDivisionError，走不到 nan_to_num。
                tau = 1.0 - jnp.asarray(time, dtype=jnp.float32)
                sq = (1.0 - tau) ** 2
                inv_r2 = (sq + tau**2) / sq
                c = jnp.nan_to_num((1.0 - tau) / tau, posinf=rtc_max_guidance_weight)
                gw = jnp.nan_to_num(c * inv_r2, posinf=rtc_max_guidance_weight)
                gw = jnp.minimum(gw, rtc_max_guidance_weight)
                v_t = v_t - gw * correction

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        if rtc_prev_chunk is None:
            x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        else:
            # RTC 路径每步要跑 vjp，用 python 循环展开（num_steps 是 python int 时可行），
            # 避免在 while_loop 里做反向传播。
            carry = (noise, 1.0)
            for _ in range(int(num_steps)):
                carry = step(carry)
            x_0 = carry[0]
        return x_0

    def generate_subtask(
        self,
        observation: _model.Observation,
        *,
        max_tokens: int = 200,
    ) -> jnp.ndarray:
        """Stage 1 of pi0.5 inference: autoregressively generate subtask tokens.

        Uses greedy decoding (argmax). Runs in eager Python (not JIT) because
        the loop length is dynamic and KV cache grows each step.

        Args:
            observation: Batched observation with prefix-only tokenized_prompt.
            max_tokens: Maximum number of subtask tokens to generate.

        Returns:
            int32[B, gen_len] — generated token IDs including EOS.
        """
        observation = jax.tree.map(jnp.asarray, observation)
        observation = _model.preprocess_observation(None, observation, train=False)
        PALIGEMMA_EOS_TOKEN = 1

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        (prefix_out, _), kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None], mask=prefix_attn_mask, positions=positions
        )

        B = prefix_tokens.shape[0]
        prefix_S = prefix_tokens.shape[1]

        # Find the actual last real token INDEX in the sequence (not count-based).
        # sum(mask) is wrong as an index when masked-out regions (e.g. unused camera)
        # sit before real text tokens.
        seq_indices = jnp.arange(prefix_S)[None, :]  # [1, S]
        last_pos = jnp.max(
            jnp.where(prefix_mask, seq_indices, -1), axis=1
        ).astype(jnp.int32)  # [B]
        last_hidden = prefix_out[jnp.arange(B), last_pos, :]  # [B, d]
        logits = self.PaliGemma.llm(
            last_hidden[:, None, :], method="decode_to_logits"
        )  # [B, 1, V]

        generated: list[jnp.ndarray] = []
        # Position encoding uses cumulative count (not sequence index).
        num_real = jnp.sum(prefix_mask, axis=1)
        next_pos = num_real.astype(jnp.int32)  # [B]

        for i in range(max_tokens):
            next_token = jnp.argmax(logits[:, -1, :], axis=-1)  # [B]
            generated.append(next_token)

            if jnp.all(next_token == PALIGEMMA_EOS_TOKEN):
                break

            next_emb = self.PaliGemma.llm(
                next_token[:, None], method="embed"
            )  # [B, 1, d]

            gen_count = i + 1
            gen_mask = jnp.ones((B, gen_count), dtype=jnp.bool_)
            full_mask = jnp.concatenate(
                [prefix_mask, gen_mask], axis=1
            )  # [B, prefix_S + gen_count]
            attn_mask = full_mask[:, None, :]  # [B, 1, prefix_S + gen_count]

            new_positions = next_pos[:, None]  # [B, 1]

            (new_out, _), kv_cache = self.PaliGemma.llm(
                [next_emb, None],
                mask=attn_mask,
                positions=new_positions,
                kv_cache=kv_cache,
            )

            logits = self.PaliGemma.llm(
                new_out, method="decode_to_logits"
            )  # [B, 1, V]
            next_pos = next_pos + 1

        if not generated:
            return jnp.zeros((B, 0), dtype=jnp.int32)
        return jnp.stack(generated, axis=1)  # [B, gen_len]
