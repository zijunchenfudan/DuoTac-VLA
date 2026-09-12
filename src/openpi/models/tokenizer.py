import logging
import os

import jax
import numpy as np
import orbax.checkpoint as ocp
import sentencepiece
from transformers import AutoProcessor

import openpi.models.pi0_config as pi0_config
import openpi.models.utils.fsq_tokenizer as fsq_tokenizer
import openpi.shared.download as download


class PaligemmaTokenizer:
    """PaliGemma tokenizer with DuoTac-VLA's static tactile route.

    The static route converts only the instantaneous tactile observation (t[-1])
    into 256-bin language tokens, providing contact evidence to the VLM. Historical
    observations remain exclusively in DynamicTactileEncoder, avoiding H*D prompt
    tokens and preserving the temporal decoupling between the two routes.
    """

    def __init__(
        self,
        max_len: int = 48,
        tactile_num_arms: int = 1,
        tactile_num_fingers: int = 5,
        tactile_per_finger_dim: int = 4,
        stage_aware_gating_enabled: bool = True,
        stage_state_index: int | tuple[int, ...] | tuple[tuple[int, ...], ...] = 7,
        static_route_activation_threshold: float | tuple[float, ...] = -0.90,
    ):
        """
        Args:
            max_len: Final token sequence length.
            tactile_num_arms: 手臂（手）数量，1 = 单臂，2 = 双臂。触觉按臂优先布局拼接，
                双臂即 [臂0 的 20 维, 臂1 的 20 维]。
            tactile_num_fingers / tactile_per_finger_dim: Tactile layout; defaults to
                five fingers with four dimensions each (20 total per arm). Used only to validate
                the last dimension of the tactile input.
            stage_aware_gating_enabled: Whether to activate tactile routes by inferred task stage.
                STATIC 在 OPEN 阶段关闭（不写 "Tactile: ..." 段），在 PRE_CONTACT / CONTACT 打开。
                激活判据只看末端执行器的闭合信号，不看触觉本身 —— 触觉是否显著是 DYNAMIC 路由的
                判据（见 Pi0._dynamic_route_stage_mask），两条路由据此保持职责分离：
                STATIC 由运动学决定「该不该给 VLM 看触觉」，DYNAMIC 由触觉自身决定「是否已接触」。
                双臂时两臂合一：逐臂算出各自的闭合状态后取或，任一条臂离开 OPEN 就注入整段触觉。
                dynamic 路由是逐臂门控的（定长 mask，无结构代价），而这里写的是 prompt 文本，
                逐臂开关会让 prompt 结构在四种形态间抖动，所以刻意用更粗的粒度。
            stage_state_index / static_route_activation_threshold: 闭合信号的 state 维度与阈值。
                每臂一个维度时可写标量或扁平元组；多自由度末端执行器每臂给一组维度，取均值。
                During training, ModelTransformFactory forwards the matching Pi0Config fields.
                These defaults apply only when PaligemmaTokenizer is instantiated directly.
        """
        self._max_len = max_len

        path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with path.open("rb") as f:
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

        self._tac_num_arms = tactile_num_arms
        self._tac_num_fingers = tactile_num_fingers
        self._tac_per_finger_dim = tactile_per_finger_dim
        # 触觉总维度：双臂 = 2 × 每臂 20 维，用于校验输入。
        self._tac_d = tactile_num_arms * tactile_num_fingers * tactile_per_finger_dim
        self._stage_aware_gating_enabled = stage_aware_gating_enabled
        # 每臂一组 state 维度：单夹爪是一个维度，多自由度末端执行器是若干维取均值。
        self._stage_state_groups = pi0_config.per_arm_index_groups(
            stage_state_index, tactile_num_arms, "stage_state_index", flat_is_per_arm=True
        )
        self._static_route_activation_thresholds = pi0_config.broadcast_per_arm(
            static_route_activation_threshold, tactile_num_arms, "static_route_activation_threshold"
        )


    def _encode_static_tactile(self, tactile: np.ndarray) -> str:
        """Encode the instantaneous tactile observation for the static VLM route.

        双臂时整段 40 维一起编码（臂优先顺序：前 20 维臂0、后 20 维臂1），prompt 里仍然只有
        一个 'Tactile:' 段，不区分左右手——顺序本身已经隐含了归属。
        """
        current = np.asarray(tactile, dtype=np.float32)
        if current.ndim == 1:
            current = current[None, :]
        if current.shape[-1] != self._tac_d:
            raise ValueError(
                f"tactile last dimension ({current.shape[-1]}) does not match "
                f"num_arms*num_fingers*per_finger_dim "
                f"({self._tac_num_arms}*{self._tac_num_fingers}*{self._tac_per_finger_dim}"
                f"={self._tac_d})."
            )

        current = current[-1]
        discretized = np.digitize(current, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        return " ".join(map(str, discretized))

    def tokenize(
        self,
        prompt: str,
        state: np.ndarray | None = None,
        tactile: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Tokenize prompt with optional discrete state and tactile.

        Args:
            prompt: Task description.
            state: State vector [D_s], already normalized to [-1, 1]. It is digitized into
                256 bins and inserted as
                'State: <bins>'.
            tactile: Tactile signal already normalized to [-1, 1], as one frame [D] or
                history [H, D]. D must equal num_arms * num_fingers * per_finger_dim
                (单臂 20，双臂 40). Only the current frame (t[-1]) is flattened after being
                digitized into 256 integer bins (0..255), producing 'Tactile: <bins>'。
                双臂也只有这一个 'Tactile:' 段，整段 40 维按臂优先顺序写入，不区分左右手。
        """
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")

        if state is not None or tactile is not None:
            # Pi05 format: state and static-route tactile evidence are language inputs.
            prompt_parts = [f"Task: {cleaned_text}"]

            if state is not None:
                discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
                state_str = " ".join(map(str, discretized_state))
                prompt_parts.append(f"State: {state_str}")

            # Stage-aware activation: STATIC is off at OPEN and on at PRE_CONTACT/CONTACT.
            # 与逐臂门控的 dynamic 路由不同，static 路由写的是 prompt 文本，逐臂开关会让
            # prompt 出现「都不注入/只左手/只右手/两只手」四种结构，token 数和 "Action:" 的
            # 位置随之抖动。因此这里两臂合一：任一条臂离开 OPEN 就注入整段触觉，
            # prompt 结构始终只有「有/无」两种，与单臂完全同构。
            static_route_active = True
            if self._stage_aware_gating_enabled and tactile is not None and state is not None:
                state_arr = np.asarray(state).reshape(-1)
                arm_active = [
                    # 闭合信号 = 该臂那组 state 维度的均值，与 Pi0._dynamic_route_stage_mask 一致。
                    float(np.mean(state_arr[list(dims)])) > thr
                    for dims, thr in zip(
                        self._stage_state_groups, self._static_route_activation_thresholds
                    )
                    if state_arr.shape[0] > max(dims)
                ]
                # state 维度取不到任何一条臂的闭合信号时退回「始终注入」，与原行为一致。
                if arm_active:
                    static_route_active = any(arm_active)

            if tactile is not None and static_route_active:
                prompt_parts.append(f"Tactile: {self._encode_static_tactile(tactile)}")

            full_prompt = ", ".join(prompt_parts) + ";\nAction: "
            tokens = self._tokenizer.encode(full_prompt, add_bos=True)
        else:
            # Pi0 format: state goes to the continuous action expert; encode only the task text here.
            tokens = self._tokenizer.encode(cleaned_text, add_bos=True) + self._tokenizer.encode("\n")

        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            mask = [True] * tokens_len + padding
            tokens = tokens + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len

        return np.asarray(tokens), np.asarray(mask)

    def tokenize_high_level_prefix(self, high_prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """Tokenize only the high-level prefix for subtask inference.

        Produces: [BOS] "Task: <high>. Subtask: " [PAD...]
        The model will autoregressively complete the subtask at inference time.

        Returns:
            tokens: int32[max_len]
            mask:   bool[max_len] — True for real tokens, False for padding.
        """
        import string
        cleaned_high = high_prompt.lower().strip().replace("_", " ").replace("\n", " ")
        if cleaned_high and cleaned_high[-1] in string.punctuation:
            cleaned_high = cleaned_high[:-1]
        prefix_str = f"Task: {cleaned_high}. Subtask: "
        tokens = self._tokenizer.encode(prefix_str, add_bos=True)

        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            pad_len = self._max_len - tokens_len
            mask = [True] * tokens_len + [False] * pad_len
            tokens = tokens + [0] * pad_len
        else:
            if tokens_len > self._max_len:
                logging.warning(
                    f"Prefix token length ({tokens_len}) exceeds max ({self._max_len}), truncating."
                )
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len

        return np.asarray(tokens, dtype=np.int32), np.asarray(mask, dtype=np.bool_)

    def detokenize(self, tokens: np.ndarray) -> str:
        """Decode token IDs back to text, skipping padding (0) and EOS (1)."""
        # PaliGemma special token IDs
        PALIGEMMA_EOS_TOKEN = 1
        valid = [int(t) for t in tokens if t != 0 and t != PALIGEMMA_EOS_TOKEN]
        return self._tokenizer.decode(valid)

class FASTTokenizer:
    def __init__(self, max_len: int = 256, fast_tokenizer_path: str = "physical-intelligence/fast"):
        self._max_len = max_len

        # Download base PaliGemma tokenizer
        path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with path.open("rb") as f:
            self._paligemma_tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

        # Instantiate FAST tokenizer
        self._fast_tokenizer = AutoProcessor.from_pretrained(fast_tokenizer_path, trust_remote_code=True)
        self._fast_skip_tokens = 128  # Skip last 128 tokens in PaliGemma vocab since they are special tokens

    def tokenize(
        self, prompt: str, state: np.ndarray, actions: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cleaned_text = prompt.lower().strip().replace("_", " ")

        # Convention: state gets discretized into 256 discrete bins (assumed range after normalization: [-1, 1])
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

        # Convention: prefix includes prompt and string-representation of state, followed by ';'
        state_str = " ".join(map(str, discretized_state))
        prefix = f"Task: {cleaned_text}, State: {state_str};\n"
        prefix_tokens = self._paligemma_tokenizer.encode(prefix, add_bos=True)

        if actions is not None:
            # Tokenize actions with FAST tokenizer --> map to last tokens in PaliGemma vocab
            action_tokens = self._fast_tokenizer(actions[None])[0]
            action_tokens_in_pg = self._act_tokens_to_paligemma_tokens(action_tokens)

            # Convention: postfix contains 'Action:' followed by FAST tokens, followed by '|'
            postfix_tokens = (
                self._paligemma_tokenizer.encode("Action: ")
                + action_tokens_in_pg.tolist()
                + self._paligemma_tokenizer.encode("|", add_eos=True)
            )
        else:
            postfix_tokens = []

        # Create output token sequence & masks
        # AR mask is 0 on prefix (bidirectional attention) and 1 on postfix (causal attention to all previous tokens)
        tokens = prefix_tokens + postfix_tokens
        token_mask = [True] * len(tokens)
        ar_mask = [0] * len(prefix_tokens) + [1] * len(postfix_tokens)
        loss_mask = [False] * len(prefix_tokens) + [True] * len(postfix_tokens)  # Loss on postfix only

        # Pad tokens to max length
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            tokens = tokens + padding
            token_mask = token_mask + padding
            ar_mask = ar_mask + padding
            loss_mask = loss_mask + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            token_mask = token_mask[: self._max_len]
            ar_mask = ar_mask[: self._max_len]
            loss_mask = loss_mask[: self._max_len]

        return np.asarray(tokens), np.asarray(token_mask), np.asarray(ar_mask), np.asarray(loss_mask)

    def extract_actions(self, tokens: np.ndarray, action_horizon: int, action_dim: int) -> np.ndarray:
        # Decode predicted output tokens
        decoded_tokens = self._paligemma_tokenizer.decode(tokens.tolist())

        # Extract actions from FAST model outputs
        if "Action: " not in decoded_tokens:
            return np.zeros((action_horizon, action_dim), dtype=np.float32)

        # Extract actions from decoded tokens
        raw_action_tokens = np.array(
            self._paligemma_tokenizer.encode(decoded_tokens.split("Action: ")[1].split("|")[0].strip())
        )
        action_tokens = self._act_tokens_to_paligemma_tokens(raw_action_tokens)
        return self._fast_tokenizer.decode(
            [action_tokens.tolist()], time_horizon=action_horizon, action_dim=action_dim
        )[0]

    def _act_tokens_to_paligemma_tokens(self, tokens: np.ndarray | list[int]) -> np.ndarray:
        if isinstance(tokens, list):
            tokens = np.array(tokens)
        return self._paligemma_tokenizer.vocab_size() - 1 - self._fast_skip_tokens - tokens


###########################################################################
## The tokenizers below are used for RoboArena baseline implementations. ##
## They are *not* used for pi0-style models.                             ##
###########################################################################


class BinningTokenizer:
    """
    Standard RT-2 / OpenVLA style binning tokenizer.
    """

    def __init__(self, max_len: int = 256, n_bins: int = 256):
        self._max_len = max_len
        self._n_bins = n_bins

        # Download base PaliGemma tokenizer
        path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with path.open("rb") as f:
            self._paligemma_tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

        self._fast_skip_tokens = 128  # Skip last 128 tokens in PaliGemma vocab since they are special tokens

    def tokenize(
        self, prompt: str, state: np.ndarray, actions: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Tokenize a prompt and state into a sequence of tokens.

        Args:
            prompt: The text prompt to tokenize.
            state: The state array to discretize and tokenize.
            actions: Must be None. Action encoding is not currently supported.

        Returns:
            A tuple of (tokens, token_mask, ar_mask, targets).

        Raises:
            NotImplementedError: If actions is not None.
        """
        cleaned_text = prompt.lower().strip().replace("_", " ")

        # Convention: state gets discretized into 256 discrete bins (assumed range after normalization: [-1, 1])
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

        # Convention: prefix includes prompt and string-representation of state, followed by ';'
        state_str = " ".join(map(str, discretized_state))
        prefix = f"Task: {cleaned_text}, State: {state_str};\n"
        prefix_tokens = self._paligemma_tokenizer.encode(prefix, add_bos=True)

        if actions is not None:
            raise NotImplementedError("BinningTokenizer does not support encoding actions atm (only for inference use)")
        postfix_tokens = []

        # Create output token sequence & masks
        # AR mask is 0 on prefix (bidirectional attention) and 1 on postfix (causal attention to all previous tokens)
        tokens = prefix_tokens + postfix_tokens
        token_mask = [True] * len(tokens)
        ar_mask = [0] * len(prefix_tokens) + [1] * len(postfix_tokens)
        loss_mask = [False] * len(prefix_tokens) + [True] * len(postfix_tokens)  # Loss on postfix only

        # Pad tokens to max length
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            tokens = tokens + padding
            token_mask = token_mask + padding
            ar_mask = ar_mask + padding
            loss_mask = loss_mask + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            token_mask = token_mask[: self._max_len]
            ar_mask = ar_mask[: self._max_len]
            loss_mask = loss_mask[: self._max_len]

        return np.asarray(tokens), np.asarray(token_mask), np.asarray(ar_mask), np.asarray(loss_mask)

    def extract_actions(self, tokens: np.ndarray, action_horizon: int, action_dim: int) -> np.ndarray:
        # Decode predicted output tokens
        decoded_tokens = self._paligemma_tokenizer.decode(tokens.tolist())

        # Extract actions from FAST model outputs
        if "Action: " not in decoded_tokens:
            return np.zeros((action_horizon, action_dim), dtype=np.float32)

        # Extract actions from decoded tokens
        raw_action_tokens = np.array(
            self._paligemma_tokenizer.encode(decoded_tokens.split("Action: ")[1].split("|")[0].strip())
        )
        action_tokens = self._act_tokens_to_paligemma_tokens(raw_action_tokens)
        if len(action_tokens) < action_horizon * action_dim:
            return np.zeros([action_horizon, action_dim], dtype=np.float32)
        action_tokens = action_tokens[: (action_horizon * action_dim)].reshape([action_horizon, action_dim])
        return action_tokens / self._n_bins * 2 - 1

    def _act_tokens_to_paligemma_tokens(self, tokens: np.ndarray | list[int]) -> np.ndarray:
        if isinstance(tokens, list):
            tokens = np.array(tokens)
        return self._paligemma_tokenizer.vocab_size() - 1 - self._fast_skip_tokens - tokens


class FSQTokenizer:
    """
    FSQ tokenizer from the FAST paper baselines.
    """

    def __init__(self, max_len: int = 256, fsq_tokenizer_path: str | None = None):
        self._max_len = max_len

        assert fsq_tokenizer_path is not None, "fsq_tokenizer_path must be provided"
        # Download tokenizer
        path = download.maybe_download(fsq_tokenizer_path)
        tok_path = os.path.join(path, os.listdir(path)[0])

        # Split step from path
        step = int(tok_path.split("/")[-1])
        base_path = tok_path.rsplit("/", 1)[0]

        mgr = ocp.CheckpointManager(
            base_path,
            item_handlers={
                "params": ocp.StandardCheckpointHandler(),
                "opt_state": ocp.StandardCheckpointHandler(),
                "config": ocp.JsonCheckpointHandler(),
            },
            options=ocp.CheckpointManagerOptions(max_to_keep=1),
        )

        try:
            restored = mgr.restore(
                step, args=ocp.args.Composite(config=ocp.args.JsonRestore(), params=ocp.args.StandardRestore())
            )
            config = restored["config"]
            self._params = restored["params"]
            self._fsq_tokenizer = fsq_tokenizer.FsqAttentionTokenizer(**config)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load FSQ tokenizer checkpoint from {fsq_tokenizer_path}. Error: {e!s}"
            ) from e

        # Compile tokenize and detokenize functions
        self._tokenize_fn = jax.jit(
            lambda params, x: self._fsq_tokenizer.apply({"params": params}, x, method=self._fsq_tokenizer.tokenize)
        )
        self._detokenize_fn = jax.jit(
            lambda params, x: self._fsq_tokenizer.apply({"params": params}, x, method=self._fsq_tokenizer.detokenize)
        )

        # Download base PaliGemma tokenizer
        path = download.maybe_download("gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"})
        with path.open("rb") as f:
            self._paligemma_tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())

        self._fast_skip_tokens = 128  # Skip last 128 tokens in PaliGemma vocab since they are special tokens

    def tokenize(
        self, prompt: str, state: np.ndarray, actions: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cleaned_text = prompt.lower().strip().replace("_", " ")

        # Convention: state gets discretized into 256 discrete bins (assumed range after normalization: [-1, 1])
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

        # Convention: prefix includes prompt and string-representation of state, followed by ';'
        state_str = " ".join(map(str, discretized_state))
        prefix = f"Task: {cleaned_text}, State: {state_str};\n"
        prefix_tokens = self._paligemma_tokenizer.encode(prefix, add_bos=True)

        if actions is not None:
            raise NotImplementedError("FSQTokenizer does not support encoding actions atm (only for inference use)")
        postfix_tokens = []

        # Create output token sequence & masks
        # AR mask is 0 on prefix (bidirectional attention) and 1 on postfix (causal attention to all previous tokens)
        tokens = prefix_tokens + postfix_tokens
        token_mask = [True] * len(tokens)
        ar_mask = [0] * len(prefix_tokens) + [1] * len(postfix_tokens)
        loss_mask = [False] * len(prefix_tokens) + [True] * len(postfix_tokens)  # Loss on postfix only

        # Pad tokens to max length
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            tokens = tokens + padding
            token_mask = token_mask + padding
            ar_mask = ar_mask + padding
            loss_mask = loss_mask + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            token_mask = token_mask[: self._max_len]
            ar_mask = ar_mask[: self._max_len]
            loss_mask = loss_mask[: self._max_len]

        return np.asarray(tokens), np.asarray(token_mask), np.asarray(ar_mask), np.asarray(loss_mask)

    def extract_actions(self, tokens: np.ndarray, action_horizon: int, action_dim: int) -> np.ndarray:
        # Decode predicted output tokens
        decoded_tokens = self._paligemma_tokenizer.decode(tokens.tolist())

        # Extract actions from FAST model outputs
        if "Action: " not in decoded_tokens:
            return np.zeros((action_horizon, action_dim), dtype=np.float32)

        # Extract actions from decoded tokens
        raw_action_tokens = np.array(
            self._paligemma_tokenizer.encode(decoded_tokens.split("Action: ")[1].split("|")[0].strip())
        )
        action_tokens = self._act_tokens_to_paligemma_tokens(raw_action_tokens)
        try:
            # Move computation to CPU and compile on-demand
            device = jax.devices("cpu")[0]
            with jax.default_device(device):
                detok_act = self._detokenize_fn(self._params, action_tokens[None, ...])[0]
            return detok_act[: action_horizon * action_dim].reshape([action_horizon, action_dim])
        except Exception as e:
            logging.warning(f"Error decoding FSQ: {e}")
            return np.zeros((action_horizon, action_dim))

    def _act_tokens_to_paligemma_tokens(self, tokens: np.ndarray | list[int]) -> np.ndarray:
        if isinstance(tokens, list):
            tokens = np.array(tokens)
        return self._paligemma_tokenizer.vocab_size() - 1 - self._fast_skip_tokens - tokens
