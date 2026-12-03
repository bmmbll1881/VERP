"""Unit tests for shopping_grpo.training.sft.dataset (action-token masking & splits)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SFT_DATASET_PATH = (
    REPO_ROOT
    / "results"
    / "VERP-minimal"
    / "server-assets"
    / "src"
    / "shopping_grpo"
    / "training"
    / "sft"
    / "dataset.py"
)

pytestmark = pytest.mark.skipif(
    not SFT_DATASET_PATH.is_file(),
    reason="gitignored server-assets SFT dataset module not present",
)


class FakeChatTokenizer:
    """Deterministic char-level tokenizer and chat template for SFT mask testing."""

    def __init__(self, gen_suffix: str = "") -> None:
        self.gen_suffix = gen_suffix

    def apply_chat_template(
        self,
        messages: list[dict],
        tools=None,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        parts = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content") or ""
            calls = msg.get("tool_calls") or []
            call_str = "".join(
                f"<call:{c['function']['name']}={json.dumps(c['function']['arguments'], sort_keys=True)}>"
                for c in calls
            )
            parts.append(f"<{role}>{content}{call_str}</{role}>")
        if add_generation_prompt:
            parts.append("<assistant>" + self.gen_suffix)
        return "".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        assert not add_special_tokens
        return {"input_ids": [ord(ch) for ch in text]}


@pytest.fixture(scope="module")
def sft_mod(module_loader):
    return module_loader(SFT_DATASET_PATH, "verp_test_sft_dataset")


def _sample_messages() -> list[dict]:
    return [
        {"role": "system", "content": "SYS_PROMPT"},
        {"role": "user", "content": "USER_QUERY"},
        {
            "role": "assistant",
            "content": "THINK_OK",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_products", "arguments": '{"query": "blue mug"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "OBS_RESULT"},
        {"role": "assistant", "content": "FINAL_DONE"},
    ]


def test_normalize_messages_for_chat_template_parses_dicts_without_mutating_input(sft_mod) -> None:
    original = _sample_messages()
    normalized = sft_mod.normalize_messages_for_chat_template(original)
    assert normalized is not None
    assert isinstance(original[2]["tool_calls"][0]["function"]["arguments"], str)
    assert normalized[2]["tool_calls"][0]["function"]["arguments"] == {"query": "blue mug"}

    bad_json = [
        {"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": "{bad"}}]},
    ]
    assert sft_mod.normalize_messages_for_chat_template(bad_json) is None

    non_dict_json = [
        {"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": "[1, 2]"}}]},
    ]
    assert sft_mod.normalize_messages_for_chat_template(non_dict_json) is None


@pytest.mark.parametrize("gen_suffix", ["", "\n"])
def test_build_supervised_example_masks_non_assistant_tokens(sft_mod, gen_suffix: str) -> None:
    tok = FakeChatTokenizer(gen_suffix=gen_suffix)
    ex = sft_mod.build_supervised_example(_sample_messages(), tools=[], tokenizer=tok, max_length=4096)
    assert ex is not None
    assert len(ex["input_ids"]) == len(ex["attention_mask"]) == len(ex["labels"])
    assert all(m == 1 for m in ex["attention_mask"])

    for token_id, label in zip(ex["input_ids"], ex["labels"]):
        assert label in (sft_mod.IGNORE_INDEX, token_id)

    supervised_text = "".join(chr(lbl) for lbl in ex["labels"] if lbl != sft_mod.IGNORE_INDEX)
    assert "SYS_PROMPT" not in supervised_text
    assert "USER_QUERY" not in supervised_text
    assert "OBS_RESULT" not in supervised_text
    assert "THINK_OK" in supervised_text
    assert "search_products" in supervised_text
    assert "FINAL_DONE" in supervised_text


def test_build_supervised_example_drops_invalid_or_overlong(sft_mod) -> None:
    tok = FakeChatTokenizer()
    msgs = _sample_messages()
    assert sft_mod.build_supervised_example(msgs, tools=[], tokenizer=tok, max_length=20) is None
    assert sft_mod.build_supervised_example([{"role": "user", "content": "hi"}], tools=[], tokenizer=tok) is None

    bad_msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "s", "arguments": "not-json"}}]},
    ]
    assert sft_mod.build_supervised_example(bad_msgs, tools=[], tokenizer=tok) is None


def test_load_supervised_examples_filters_and_counts(sft_mod, tmp_path: Path) -> None:
    tok = FakeChatTokenizer()
    rows = [
        {"task_id": 10, "trajectory_id": "t1", "messages": _sample_messages(), "tools": []},
        {"task_id": 20, "trajectory_id": "t2", "messages": _sample_messages(), "tools": []},
        {"task_id": 10, "trajectory_id": "t3", "messages": [{"role": "user", "content": "no_assistant"}]},
    ]
    jsonl_path = tmp_path / "sft.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    examples, stats = sft_mod.load_supervised_examples(jsonl_path, tok, max_length=4096, task_ids=[10])
    assert stats == {"total": 3, "kept": 1, "dropped": 1, "filtered_out": 1, "matched": 2}
    assert len(examples) == 1
    assert examples[0]["task_id"] == 10
    assert examples[0]["trajectory_id"] == "t1"


def test_split_rows_by_task_and_select_training_examples(sft_mod) -> None:
    rows = [{"task_id": tid, "trajectory_id": f"{tid}_{k}"} for tid in range(1, 21) for k in range(2)]
    train_a, val_a = sft_mod.split_rows_by_task(rows, validation_ratio=0.1, seed=42)
    train_b, val_b = sft_mod.split_rows_by_task(rows, validation_ratio=0.1, seed=42)

    assert train_a == train_b
    assert val_a == val_b
    train_tids = {r["task_id"] for r in train_a}
    val_tids = {r["task_id"] for r in val_a}
    assert train_tids.isdisjoint(val_tids)
    assert len(train_tids | val_tids) == 20

    with pytest.raises(ValueError):
        sft_mod.split_rows_by_task(rows, validation_ratio=1.0)

    picked_count = sft_mod.select_training_examples(rows, count=5, seed=99)
    picked_count_repeat = sft_mod.select_training_examples(rows, count=5, seed=99)
    assert len(picked_count) == 5
    assert picked_count == picked_count_repeat

    picked_ratio = sft_mod.select_training_examples(rows, ratio=0.25, seed=99)
    assert len(picked_ratio) == 10

    with pytest.raises(ValueError):
        sft_mod.select_training_examples(rows, count=5, ratio=0.2)
    with pytest.raises(ValueError):
        sft_mod.select_training_examples(rows, count=0)
    with pytest.raises(ValueError):
        sft_mod.select_training_examples(rows, ratio=1.5)
