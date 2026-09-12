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

def dynamic_posemb_sincos(positions, embedding_dim, *,
                         min_period=2 * jnp.pi, max_period=10000.0):
    if embedding_dim % 2 != 0:
        raise ValueError(f"temporal PE embedding_dim ({embedding_dim}) must be even")
    positions = jnp.asarray(positions, dtype=jnp.float32)
    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = positions[:, None] / period[None, :] * 2 * jnp.pi
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class DynamicTactileEncoder(nnx.Module):
    """Extract per-finger short-horizon contact dynamics for low-level control.

    Input:
        [B, history_len, num_fingers, per_finger_dim] -> [B, F, target_width]

    双臂时 num_fingers 传入的是「所有手臂的手指总数」（臂数 × 每臂手指数，例如 2×5=10），
    输入按臂优先顺序展平为 F 个 token。finger_identity_emb 因此为每个 (臂, 手指) 组合
    学到独立的身份向量，模型可以区分左手拇指与右手拇指。
    """

    def __init__(
        self,
        per_finger_dim: int,
        hidden_dim: int,
        target_width: int,
        num_fingers: int = 5,
        *,
        has_history: bool = False,
        rngs: nnx.Rngs,
    ):
        self.has_history = has_history
        self.target_width = target_width
        self.num_fingers = num_fingers

        # per-finger MLP: per_finger_dim → hidden → target_width
        self.input_norm = nnx.LayerNorm(per_finger_dim, rngs=rngs)
        self.linear_in = nnx.Linear(per_finger_dim, hidden_dim, rngs=rngs)
        self.linear_out = nnx.Linear(hidden_dim, target_width, rngs=rngs)

        # Each finger has an independent target_width-dimensional embedding.
        self.finger_identity_emb = nnx.Embed(
            num_embeddings=num_fingers, features=target_width, rngs=rngs,
        )

        if has_history:
            self.qk_norm = nnx.LayerNorm(target_width, rngs=rngs)
            self.temporal_query_proj = nnx.Linear(
                target_width, target_width, use_bias=False, rngs=rngs
            )
            self.temporal_key = nnx.Linear(
                target_width, target_width, use_bias=False, rngs=rngs
            )
            self.temporal_value = nnx.Linear(
                target_width, target_width, use_bias=False, rngs=rngs
            )
            # Zero-init residual: training starts as identity (no history influence)
            self.temporal_out_proj = nnx.Linear(
                target_width, target_width, use_bias=False,
                kernel_init=nnx.initializers.zeros_init(),
                rngs=rngs,
            )

        # --- Output norm (post-residual) ---
        self.semantic_norm = nnx.LayerNorm(target_width, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        """x: [B, H, F, D]  (always 4D — caller provides H dim, even if H=1).
        Returns:  [B, F, target_width]

        Whether tactile tokens participate in attention is decided by the outer Pi0
        from the gripper state (input_mask). This encoder only creates tokens and does
        not perform gating.
        """
        if x.ndim != 4:
            raise ValueError(
                f"DynamicTactileEncoder expects 4D input [B, H, F, D], got ndim={x.ndim}. "
                f"For single-frame, pass [B, 1, F, D]."
            )
        B, H, F, D = x.shape
        if F != self.num_fingers:
            raise ValueError(f"Expected F={self.num_fingers} fingers, got {F}")

        token_dtype = self.linear_in.kernel.value.dtype  # follow weight dtype

        # 1. Per-frame, per-finger MLP projection
        tokens = self._mlp(x.reshape(B * H, F, D))                              # [B*H, F, W]
        tokens = tokens.reshape(B, H, F, self.target_width)

        # 2. Add finger identity PE
        finger_ids = jnp.arange(F)
        finger_pe = self.finger_identity_emb(finger_ids).astype(token_dtype)    # [F, W]

        if not self.has_history:
            out = tokens[:, 0, :, :] + finger_pe[None, :, :]                   # [B, F, W]
            return self.semantic_norm(out)

        # Pool each finger's short-horizon contact dynamics with temporal attention.
        # Add a temporal sinusoidal positional encoding.
        positions = jnp.arange(H) - (H - 1)
        time_pe = dynamic_posemb_sincos(positions, self.target_width).astype(token_dtype)
        tokens = tokens + finger_pe[None, None, :, :] + time_pe[None, :, None, :]

        # 3. Per-finger temporal attention pool
        tokens_per_finger = tokens.transpose(0, 2, 1, 3).reshape(B * F, H, self.target_width)

        # QK pre-norm (LLaMA-style); V uses raw tokens for signal preservation
        tokens_normed = self.qk_norm(tokens_per_finger)
        q = self.temporal_query_proj(tokens_normed[:, -1:, :])                  # [B*F, 1, W]
        k = self.temporal_key(tokens_normed)                                    # [B*F, H, W]
        v = self.temporal_value(tokens_per_finger)                              # [B*F, H, W]  (raw)

        scale = jnp.asarray(self.target_width, dtype=jnp.float32) ** 0.5
        scale = scale.astype(q.dtype)
        scores = jnp.matmul(q, k.transpose(0, 2, 1)) / scale                    # [B*F, 1, H]
        attn = jax.nn.softmax(scores, axis=-1)
        context = jnp.matmul(attn, v)[:, 0, :]                                  # [B*F, W]
        context = self.temporal_out_proj(context)                               # zero-init: starts at 0

        # 4. Residual: current frame + (gradually learned) history context
        raw_current = tokens_per_finger[:, -1, :]                               # [B*F, W]
        pooled = raw_current + context                                          # [B*F, W]

        # 5. Reshape back, post-norm
        pooled = pooled.reshape(B, F, self.target_width)
        return self.semantic_norm(pooled)                                       # [B, F, W]

    def _mlp(self, x: jax.Array) -> jax.Array:
        """x: [..., D] → [..., W]   (D = per_finger_dim)."""
        x = self.input_norm(x)
        x = self.linear_in(x)
        x = nnx.silu(x)
        x = self.linear_out(x)
        return x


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

        # ===== Dynamic tactile encoder initialization =====
        # DynamicTactileEncoder extracts short-horizon contact dynamics as [B, F, W_ae]
        # per-finger embeddings used by the Action Expert for action denoising.
        self.tactile_mode = config.tactile_mode
        pfD = config.tactile_per_finger_dim  # 4
        nF = config.tactile_total_fingers    # 单臂 5，双臂 10（臂数 × 每臂手指数）
        hD = config.dynamic_hidden_dim       # 256
        use_history = config.dynamic_has_history
        W_ae = action_expert_config.width

        if config.use_dynamic_route:
            self.dynamic_tactile_encoder = DynamicTactileEncoder(
                per_finger_dim=pfD,
                hidden_dim=hD,
                target_width=W_ae,
                num_fingers=nF,
                has_history=use_history,
                rngs=rngs,
            )

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    def _reshape_to_per_finger(self, tactile):
        """Reshape a flat tactile tensor into per-finger form.

        Input:
            [B, tactile_dim]           -> [B, 1, total_fingers, per_finger_dim]
            [B, H, tactile_dim]        -> [B, H, total_fingers, per_finger_dim]

        The return value is always 4D: [B, H, F, D]. H=1 means current frame only.

        触觉输入按臂优先布局：双臂 40 维 = [臂0 的 20 维, 臂1 的 20 维]，
        展平后 total_fingers = 臂数 × 每臂手指数，token 顺序为
        [臂0指0, ..., 臂0指4, 臂1指0, ..., 臂1指4]。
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

    # ===== Stage-aware dynamic-route mask =====
    # OPEN disables both routes. PRE_CONTACT activates only the STATIC route. CONTACT activates
    # both routes after the historical tactile deviation crosses the dynamic activation threshold.
    def _per_arm_contact(self, tactile: jax.Array) -> jax.Array:
        """逐臂判断是否处于 CONTACT：历史窗口内接触 RMS 的峰值是否越过该臂阈值。

        Args:
            tactile: [B, D] or [B, H, D] -- normalized Observation.tactile.
        Returns:
            [B, A] bool。

        Compute RMS per frame and take the maximum over the history window (current frame only
        when H=1). This bridges intermittent force dips during light grasps: contact occurred
        within the last H frames. On calibration data, recall rose from 61% to 75% for
        Grasp_Egg carry segments and from 83% to 94% for Unplugging.
        """
        cfg = self.config
        x = self._prepare_tactile_input(tactile).astype(jnp.float32)   # [B, H, A*F, D]
        rms_per_arm = pi0_config.per_arm_contact_rms(
            x,
            num_fingers=cfg.tactile_num_fingers,
            baseline=cfg.dynamic_route_contact_baseline,
            finger_groups=cfg.dynamic_route_contact_finger_groups,
            channels=cfg.dynamic_route_contact_channel_indices,
            xp=jnp,
        )                                                              # A 个 [B, H]
        thresholds = cfg.dynamic_route_activation_thresholds
        return jnp.stack(
            [jnp.max(rms, axis=-1) > thresholds[arm] for arm, rms in enumerate(rms_per_arm)],
            axis=1,
        )                                                              # [B, A]

    def _dynamic_route_stage_mask(
        self, state: jax.Array, tactile: jax.Array, num_tactile_tokens: int
    ) -> jax.Array:
        """Activate dynamic-route tokens only during the inferred CONTACT stage.

        Args:
            state: [B, action_dim] -- normalized Observation.state（当前判据不使用，保留以便
                需要时重新引入运动学条件）。
            tactile: [B, D] or [B, H, D] -- normalized Observation.tactile.
            num_tactile_tokens: Number of tactile tokens (= total_fingers).
        Returns:
            [B, num_tactile_tokens] bool; True means the token participates in attention.

        两条路由的判据各自独立，职责分离：
            STATIC （见 PaligemmaTokenizer）看末端执行器的闭合程度，决定「该不该给 VLM 看触觉」；
            DYNAMIC（本函数）看触觉信号是否显著，决定「是否已经接触」。
        DYNAMIC 不再串联「已闭合」这一条件。原因是在多自由度末端执行器上闭合信号并不对应接触：
        在 wbc_pick 上实测，加上闭合条件对精确率零贡献（99.3% vs 99.4%），却让召回从 95.9%
        掉到 72.8%（臂0）、99.5% 掉到 59.1%（臂1）—— 存在大量「按闭合信号算是张开、实际已经
        接触」的帧（接触帧的闭合信号一直延伸到归一化下界 -1）。触觉 RMS 单独就是接近完美的
        接触检测器（F1 97.6% / 97.9%）。
        因此两条路由的开关并不互相嵌套：会出现 DYNAMIC 已打开而 STATIC 仍关闭的帧。

        双臂时逐臂独立门控：得到 [B, A] 的激活标志后广播到该臂对应的 F 个 token。
        序列长度始终是 A*F，门控只改 attention mask。左手抓取而右手张开时，右手 token
        保持屏蔽，避免未接触手的静止噪声进入动作专家；mask 本身也把「哪只手在接触」
        告诉了动作专家。
        """
        B = state.shape[0]
        if not self.config.stage_aware_gating_enabled:
            return jnp.ones((B, num_tactile_tokens), dtype=jnp.bool_)
        active = self._per_arm_contact(tactile)                        # [B, A]
        # 每条臂的激活标志复制到该臂的 F 个 token，展平顺序与 _reshape_to_per_finger 一致。
        mask = jnp.repeat(active, self.config.tactile_num_fingers, axis=1)
        return jnp.broadcast_to(mask, (B, num_tactile_tokens))

    def _encode_dynamic_route(self, tactile):
        """Encode tactile history as dynamic-route Action Expert tokens."""
        x = self._prepare_tactile_input(tactile)
        return self.dynamic_tactile_encoder(x)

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
            # Set mask=False when there is no contact (open gripper or insignificant signal),
            # preventing tactile tokens from participating in attention.
            input_mask.append(self._dynamic_route_stage_mask(obs.state, obs.tactile, T_tac))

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

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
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
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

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
