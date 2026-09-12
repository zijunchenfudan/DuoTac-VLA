import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import openpi.models.duotac_vla_config as _duotac_config


def test_duotac_route_selection():
    expected = {
        _duotac_config.TactileMode.NONE: (False, False, False),
        _duotac_config.TactileMode.STATIC: (True, True, False),
        _duotac_config.TactileMode.DYNAMIC: (True, False, True),
        _duotac_config.TactileMode.DUAL: (True, True, True),
    }

    for mode, routes in expected.items():
        config = _duotac_config.DuoTacVLAConfig(tactile_mode=mode)
        assert (config.use_tactile, config.use_static_route, config.use_dynamic_route) == routes


def test_dynamic_encoder_is_only_created_for_dynamic_routes():
    common = {
        "pi05": True,
        "paligemma_variant": "dummy",
        "action_expert_variant": "dummy",
    }

    static_model = nnx.eval_shape(
        _duotac_config.DuoTacVLAConfig(tactile_mode=_duotac_config.TactileMode.STATIC, **common).create,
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

    assert not hasattr(static_model, "dynamic_tactile_encoder")
    assert hasattr(dynamic_model, "dynamic_tactile_encoder")
    assert hasattr(dual_model, "dynamic_tactile_encoder")


def test_stage_aware_dynamic_route_activation():
    config = _duotac_config.DuoTacVLAConfig(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        static_route_activation_threshold=0.0,
        dynamic_route_activation_threshold=0.3,
        dynamic_route_contact_baseline=(0.0,) * 20,
    )
    model = nnx.eval_shape(config.create, jax.random.key(0))

    state = jnp.zeros((3, config.action_dim)).at[:, config.stage_state_index].set(
        jnp.array([-1.0, 1.0, 1.0])
    )
    tactile = jnp.stack(
        [
            jnp.zeros(config.tactile_dim),  # OPEN: both routes disabled.
            jnp.zeros(config.tactile_dim),  # PRE_CONTACT: static route only.
            jnp.ones(config.tactile_dim),   # CONTACT: static and dynamic routes.
        ]
    )

    dynamic_mask = model._dynamic_route_stage_mask(state, tactile, config.tactile_total_fingers)
    assert jnp.array_equal(dynamic_mask[:, 0], jnp.array([False, False, True]))


def _dual_arm_config(**overrides):
    """双臂配置：每臂 5 指 × 4 维 = 20 维，臂优先拼成 40 维；夹爪分别在 state[7] 和 state[15]。"""
    kwargs = dict(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        tactile_num_arms=2,
        tactile_dim=40,
        stage_state_index=(7, 15),
        static_route_activation_threshold=0.0,
        dynamic_route_activation_threshold=0.3,
        dynamic_route_contact_baseline=(0.0,) * 40,
    )
    kwargs.update(overrides)
    return _duotac_config.DuoTacVLAConfig(**kwargs)


def test_dual_arm_dimensions():
    config = _dual_arm_config()
    assert config.tactile_total_fingers == 10   # dynamic 路由的 token 数
    assert config.tactile_dim_per_arm == 20
    assert config.stage_state_indices == ((7,), (15,))   # 每臂一组维度，这里各一个
    # 标量阈值广播到每条臂。
    assert config.static_route_activation_thresholds == (0.0, 0.0)
    assert config.dynamic_route_activation_thresholds == (0.3, 0.3)


def test_dual_arm_requires_explicit_stage_state_index():
    # 双臂写标量夹爪下标会让两条臂静默共用同一维度，必须直接报错。
    with pytest.raises(ValueError, match="stage_state_index"):
        _dual_arm_config(stage_state_index=7)


def test_dual_arm_tactile_dim_must_match_layout():
    # 40 != 1 * 5 * 4，忘记设 tactile_num_arms 时应当在构造期暴露。
    with pytest.raises(AssertionError, match="tactile_dim"):
        _duotac_config.DuoTacVLAConfig(
            pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", tactile_dim=40
        )


def test_dual_arm_drop_proximity_adjusts_total_dim():
    config = _dual_arm_config(tactile_drop_proximity=True, dynamic_route_contact_baseline=None)
    assert config.tactile_per_finger_dim == 3
    assert config.tactile_dim == 30          # 2 臂 × 5 指 × 3 维
    assert config.tactile_total_fingers == 10


def test_dual_arm_gates_each_arm_independently():
    """左右手各按自己那几根手指的触觉判断接触，一只手接触不会打开另一只手的 token。"""
    config = _dual_arm_config()
    model = nnx.eval_shape(config.create, jax.random.key(0))

    # DYNAMIC 判据只看触觉，state 不参与（闭合信号只用于 STATIC 路由），这里保持全零。
    state = jnp.zeros((4, config.action_dim))

    per_arm_dim = config.tactile_dim_per_arm
    contact = jnp.ones(per_arm_dim)
    rest = jnp.zeros(per_arm_dim)
    tactile = jnp.stack(
        [
            jnp.concatenate([rest, rest]),        # 两只手都张开
            jnp.concatenate([contact, rest]),     # 只有左手接触
            jnp.concatenate([rest, contact]),     # 只有右手接触
            jnp.concatenate([contact, contact]),  # 两只手都接触
        ]
    )

    mask = model._dynamic_route_stage_mask(state, tactile, config.tactile_total_fingers)
    assert mask.shape == (4, 10)   # 序列长度恒定，门控只改 attention mask

    nF = config.tactile_num_fingers
    left_active = mask[:, :nF]
    right_active = mask[:, nF:]
    # 每条臂内部 5 个 token 的门控一致。
    assert jnp.all(left_active == left_active[:, :1])
    assert jnp.all(right_active == right_active[:, :1])
    assert jnp.array_equal(left_active[:, 0], jnp.array([False, True, False, True]))
    assert jnp.array_equal(right_active[:, 0], jnp.array([False, False, True, True]))


def test_per_arm_contact_fingers_and_channels():
    """逐臂手指组 + 固定的三轴力通道：可以避开损坏的传感器和 proximity 通道。"""
    config = _dual_arm_config(
        dynamic_route_contact_fingers=((0, 1, 2), (1, 2, 3)),   # 右臂跳过 0 号手指
    )
    assert config.dynamic_route_contact_finger_groups == ((0, 1, 2), (1, 2, 3))
    assert config.dynamic_route_contact_channel_indices == (0, 1, 2)   # 固定三轴力
    model = nnx.eval_shape(config.create, jax.random.key(0))

    state = jnp.zeros((1, config.action_dim))

    # 只在「右臂 0 号手指」和「所有手指的 proximity 通道」上放大信号：
    # 前者被右臂的手指组排除，后者被通道筛选排除，因此两条臂都不应进入 CONTACT。
    t = jnp.zeros((2, 5, 4))
    t = t.at[1, 0, :].set(10.0)      # 右臂 0 号手指（已排除）
    t = t.at[:, :, 3].set(10.0)      # proximity 通道（已排除）
    tactile = t.reshape(1, config.tactile_dim)

    mask = model._dynamic_route_stage_mask(state, tactile, config.tactile_total_fingers)
    assert not bool(mask.any()), "被排除的手指/通道不应触发 CONTACT"

    # 把右臂 1 号手指的力通道放大，右臂应当进入 CONTACT 而左臂不受影响。
    t2 = t.at[1, 1, :3].set(10.0)
    mask2 = model._dynamic_route_stage_mask(
        state, t2.reshape(1, config.tactile_dim), config.tactile_total_fingers
    )
    nF = config.tactile_num_fingers
    assert not bool(mask2[0, 0])     # 左臂仍未接触
    assert bool(mask2[0, nF])        # 右臂接触


def test_dual_arm_per_arm_thresholds_are_applied():
    """逐臂阈值分别生效：同样的触觉强度，阈值低的那条臂先进入 CONTACT。"""
    config = _dual_arm_config(dynamic_route_activation_threshold=(0.3, 0.9))
    model = nnx.eval_shape(config.create, jax.random.key(0))

    state = jnp.zeros((1, config.action_dim))
    # 两条臂触觉完全相同（RMS=0.5）：高于臂0 的 0.3，低于臂1 的 0.9。
    half = jnp.full(config.tactile_dim_per_arm, 0.5)
    tactile = jnp.concatenate([half, half])[None, :]

    mask = model._dynamic_route_stage_mask(state, tactile, config.tactile_total_fingers)
    nF = config.tactile_num_fingers
    assert bool(mask[0, 0]) is True        # 臂0 越过阈值
    assert bool(mask[0, nF]) is False      # 臂1 未越过阈值


def test_static_route_gates_on_multi_dim_closure_signal():
    """STATIC 路由：多自由度末端执行器的闭合信号取该臂那组 state 维度的均值。

    DYNAMIC 判据不看闭合信号，所以这条逻辑只在 tokenizer 里生效。
    """
    from openpi.models.tokenizer import PaligemmaTokenizer

    tok = PaligemmaTokenizer(
        max_len=512,
        tactile_num_arms=2,
        stage_state_index=((10, 11, 12, 13), (20, 21, 22, 23)),
        static_route_activation_threshold=0.0,
    )
    tactile = np.linspace(-1, 1, 40, dtype=np.float32)

    def injects(state: np.ndarray) -> bool:
        tokens, mask = tok.tokenize("task", state, tactile)
        text = tok._tokenizer.decode([int(t) for t in tokens[: int(mask.sum())]])
        return "Tactile" in text

    state = np.zeros(24, dtype=np.float32)
    assert not injects(state)                                    # 两臂均值均为 0，不越过阈值

    # 左臂均值 (1+1-1-1)/4 = 0 仍不越过；单独一维很大也不行，验证用的是均值。
    s = state.copy(); s[[10, 11]] = 1.0; s[[12, 13]] = -1.0
    assert not injects(s)
    s = state.copy(); s[10] = 3.0; s[[11, 12, 13]] = -2.0
    assert not injects(s)

    # 任一条臂的均值越过阈值即注入整段触觉（两臂合一）。
    s = state.copy(); s[[10, 11, 12, 13]] = 0.5
    assert injects(s)
    s = state.copy(); s[[20, 21, 22, 23]] = 0.5
    assert injects(s)
