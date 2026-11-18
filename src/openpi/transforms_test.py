import numpy as np
import pytest

import openpi.models.tokenizer as _tokenizer
import openpi.transforms as _transforms


def test_repack_transform():
    transform = _transforms.RepackTransform(
        structure={
            "a": {"b": "b/c"},
            "d": "e/f",
        }
    )
    item = {"b": {"c": 1}, "e": {"f": 2}}
    assert transform(item) == {"a": {"b": 1}, "d": 2}


def test_delta_actions():
    item = {"state": np.array([1, 2, 3]), "actions": np.array([[3, 4, 5], [5, 6, 7]])}

    transform = _transforms.DeltaActions(mask=[False, True])
    transformed = transform(item)

    assert np.all(transformed["state"] == np.array([1, 2, 3]))
    assert np.all(transformed["actions"] == np.array([[3, 2, 5], [5, 4, 7]]))


def test_delta_actions_noop():
    item = {"state": np.array([1, 2, 3]), "actions": np.array([[3, 4, 5], [5, 6, 7]])}

    # No-op when the mask is disabled.
    transform = _transforms.DeltaActions(mask=None)
    assert transform(item) is item

    # No-op when there are no actions in the input.
    del item["actions"]
    transform = _transforms.DeltaActions(mask=[True, False])
    assert transform(item) is item


def test_absolute_actions():
    item = {"state": np.array([1, 2, 3]), "actions": np.array([[3, 4, 5], [5, 6, 7]])}

    transform = _transforms.AbsoluteActions(mask=[False, True])
    transformed = transform(item)

    assert np.all(transformed["state"] == np.array([1, 2, 3]))
    assert np.all(transformed["actions"] == np.array([[3, 6, 5], [5, 8, 7]]))


def test_absolute_actions_noop():
    item = {"state": np.array([1, 2, 3]), "actions": np.array([[3, 4, 5], [5, 6, 7]])}

    # No-op when the mask is disabled.
    transform = _transforms.AbsoluteActions(mask=None)
    assert transform(item) is item

    # No-op when there are no actions in the input.
    del item["actions"]
    transform = _transforms.AbsoluteActions(mask=[True, False])
    assert transform(item) is item


def test_make_bool_mask():
    assert _transforms.make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
    assert _transforms.make_bool_mask(2, 0, 2) == (True, True, True, True)


def test_tokenize_prompt():
    tokenizer = _tokenizer.PaligemmaTokenizer(max_len=12)
    transform = _transforms.TokenizePrompt(tokenizer)

    data = transform({"prompt": "Hello, world!"})

    tok_prompt, tok_mask = tokenizer.tokenize("Hello, world!")
    assert np.allclose(tok_prompt, data["tokenized_prompt"])
    assert np.allclose(tok_mask, data["tokenized_prompt_mask"])


def test_tokenize_no_prompt():
    transform = _transforms.TokenizePrompt(_tokenizer.PaligemmaTokenizer())

    with pytest.raises(ValueError, match="Prompt is required"):
        transform({})


def test_pi05_prompt_has_no_tactile_section():
    tokenizer = _tokenizer.PaligemmaTokenizer(max_len=200)
    state = np.zeros(8, dtype=np.float32)
    tokens, mask = tokenizer.tokenize("Pick up the object", state)
    text = tokenizer._tokenizer.decode([int(t) for t in tokens[: int(mask.sum())]])

    assert text.startswith("Task: Pick up the object, State:")
    assert "Tactile" not in text
    assert text.rstrip().endswith("Action:")


def test_select_primary_finger_forces():
    tactile = np.arange(20, dtype=np.float32)
    transform = _transforms.SelectTactileChannels(
        indices=(0, 1, 2, 4, 5, 6, 8, 9, 10),
        raw_dim=20,
    )
    selected = transform({"tactile": tactile})["tactile"]
    np.testing.assert_array_equal(selected, [0, 1, 2, 4, 5, 6, 8, 9, 10])
    # A history window keeps the time axis and only slices channels.
    history = np.stack([tactile, tactile + 100])
    selected_history = transform({"tactile": history})["tactile"]
    assert selected_history.shape == (2, 9)
    np.testing.assert_array_equal(selected_history[1], np.array([0, 1, 2, 4, 5, 6, 8, 9, 10]) + 100)


def test_split_tactile_history_and_future_targets():
    transform = _transforms.SelectDynamicTactileHistory(
        dynamic_history_len=3,
        future_horizon=4,
    )
    tactile = np.arange(7 * 2, dtype=np.float32).reshape(7, 2)

    result = transform({"tactile": tactile})

    np.testing.assert_array_equal(result["tactile"], tactile[:3])
    np.testing.assert_array_equal(result["future_tactile"], tactile[3:7])


def test_primary_finger_selection_preserves_all_15_history_frames():
    tactile = np.arange(15 * 20, dtype=np.float32).reshape(15, 20)
    indices = (0, 1, 2, 4, 5, 6, 8, 9, 10)
    select = _transforms.SelectTactileChannels(indices=indices, raw_dim=20)
    history = _transforms.SelectDynamicTactileHistory(dynamic_history_len=15)
    result = history(select({"tactile": tactile}))
    assert result["tactile"].shape == (15, 9)
    np.testing.assert_array_equal(result["tactile"], tactile[:, indices])
    assert "future_tactile" not in result


def test_tactile_split_leaves_inference_frame_unchanged():
    transform = _transforms.SelectDynamicTactileHistory(
        dynamic_history_len=3,
        future_horizon=4,
    )
    tactile = np.arange(20, dtype=np.float32)

    result = transform({"tactile": tactile})

    np.testing.assert_array_equal(result["tactile"], tactile)
    assert "future_tactile" not in result


def test_shared_force_split_masks_future_tail_and_accepts_history_only():
    transform = _transforms.SelectDynamicTactileHistory(11, 11, allow_history_only=True)
    sequence = np.arange(22 * 9, dtype=np.float32).reshape(22, 9)
    padding = np.r_[np.zeros(13, dtype=bool), np.ones(9, dtype=bool)]
    result = transform({"tactile": sequence, "tactile_is_pad": padding})
    np.testing.assert_array_equal(result["tactile"], sequence[:11])
    np.testing.assert_array_equal(result["future_tactile"], sequence[11:])
    np.testing.assert_array_equal(result["future_tactile_mask"], [True, True] + [False] * 9)
    assert "tactile_is_pad" not in result
    inference = transform({"tactile": sequence[:11]})
    np.testing.assert_array_equal(inference["tactile"], sequence[:11])
    assert "future_tactile" not in inference
    with pytest.raises(ValueError, match="Expected at least"):
        transform({"tactile": sequence[:15]})


def test_transform_dict():
    # Rename and remove keys.
    input = {"a": {"b": 1, "c": 2}}
    output = _transforms.transform_dict({"a/b": "a/c", "a/c": None}, input)
    assert output == {"a": {"c": 1}}

    # Raises and error since the renamed key conflicts with an existing key.
    with pytest.raises(ValueError, match="Key 'a/c' already exists in output"):
        _transforms.transform_dict({"a/b": "a/c"}, input)

    # Full match is required and so nothing will be removed.
    input = {"a": {"b": 1, "c": 2}}
    output = _transforms.transform_dict({"a": None}, input)
    assert output == input

    # The regex matches the entire key and so the entire input will be removed.
    input = {"a": {"b": 1, "c": 2}}
    output = _transforms.transform_dict({"a.+": None}, input)
    assert output == {}

    # Replace keys using backreferences. All leaves named 'c' are replaced with 'd'.
    input = {"a": {"b": 1, "c": 1}, "b": {"c": 2}}
    output = _transforms.transform_dict({"(.+)/c": r"\1/d"}, input)
    assert output == {"a": {"b": 1, "d": 1}, "b": {"d": 2}}


def test_extract_prompt_from_task():
    transform = _transforms.PromptFromLeRobotTask({1: "Hello, world!"})

    data = transform({"task_index": 1})
    assert data["prompt"] == "Hello, world!"

    with pytest.raises(ValueError, match="task_index=2 not found in task mapping"):
        transform({"task_index": 2})
