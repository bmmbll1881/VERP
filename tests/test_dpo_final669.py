"""Unit tests for results/VERP-minimal/local/dpo_final669.py on CPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
DPO_PATH = REPO_ROOT / "results" / "VERP-minimal" / "local" / "dpo_final669.py"
PAIRS_DIR = REPO_ROOT / "results" / "VERP-minimal" / "server-assets" / "dpo-final669-inputs" / "pairs"


@pytest.fixture(scope="module")
def dpo_mod(module_loader, stub_factory):
    stubs = {
        "peft": stub_factory("peft", PeftModel=object, prepare_model_for_kbit_training=object),
        "transformers": stub_factory("transformers", AutoModelForMultimodalLM=object, BitsAndBytesConfig=object),
    }
    return module_loader(DPO_PATH, "verp_test_dpo_final669", stubs=stubs)


def _write_synthetic_pairs(
    pairs_dir: Path,
    *,
    train_rows: list[dict],
    dev_rows: list[dict],
    require_replay: bool = True,
    gate: dict | None = None,
    corrupt_hash: bool = False,
) -> None:
    pairs_dir.mkdir(parents=True, exist_ok=True)
    splits_meta = {}
    for split, rows in (("train", train_rows), ("dev", dev_rows)):
        p = pairs_dir / f"{split}-pairs.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if corrupt_hash and split == "train":
            sha = "0" * 64
        splits_meta[split] = {"pairs_sha256": sha}
    report = {
        "require_replay": require_replay,
        "gate": gate or {"min_train_pairs": 2, "min_train_tasks": 2, "min_dev_pairs": 1},
        "splits": splits_meta,
    }
    (pairs_dir / "pair-report.json").write_text(json.dumps(report), encoding="utf-8")


def _sample_pair(task_id: int) -> dict:
    return {
        "task_id": task_id,
        "source_ids": [f"src_{task_id}"],
        "chosen": {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
        "rejected": {"input_ids": [1, 2, 5, 6], "labels": [-100, -100, 5, 6]},
    }


def test_digest_matches_hashlib_across_chunks(dpo_mod, tmp_path: Path) -> None:
    payload = b"verp-digest-check-" * 150000  # > 2 MiB to exercise 1 MiB chunking
    file_path = tmp_path / "blob.bin"
    file_path.write_bytes(payload)
    assert dpo_mod.digest(file_path) == hashlib.sha256(payload).hexdigest()


def test_load_pairs_verifies_archived_tracked_pairs(dpo_mod) -> None:
    splits, report = dpo_mod.load_pairs(PAIRS_DIR)
    assert report["require_replay"] is True
    assert len(splits["train"]) == 12
    assert len({row["task_id"] for row in splits["train"]}) == 11
    assert len(splits["dev"]) == 11

    for split_name in ("train", "dev"):
        for pair in splits[split_name]:
            for side in ("chosen", "rejected"):
                ids = pair[side]["input_ids"]
                labels = pair[side]["labels"]
                assert len(ids) == len(labels)
                shifted_labels = labels[1:]
                active_positions = [i for i, lbl in enumerate(shifted_labels) if lbl != -100]
                assert active_positions, f"missing supervised tokens in {split_name} task={pair['task_id']} {side}"
                for pos in active_positions:
                    assert ids[pos + 1] == shifted_labels[pos]


def test_load_pairs_rejects_corrupted_and_invalid_gates(dpo_mod, tmp_path: Path) -> None:
    base_train = [_sample_pair(101), _sample_pair(102)]
    base_dev = [_sample_pair(201)]

    bad_hash_dir = tmp_path / "bad_hash"
    _write_synthetic_pairs(bad_hash_dir, train_rows=base_train, dev_rows=base_dev, corrupt_hash=True)
    with pytest.raises(SystemExit, match="hash mismatch"):
        dpo_mod.load_pairs(bad_hash_dir)

    no_replay_dir = tmp_path / "no_replay"
    _write_synthetic_pairs(no_replay_dir, train_rows=base_train, dev_rows=base_dev, require_replay=False)
    with pytest.raises(SystemExit, match="replay-verified"):
        dpo_mod.load_pairs(no_replay_dir)

    bad_gate_dir = tmp_path / "bad_gate"
    _write_synthetic_pairs(
        bad_gate_dir,
        train_rows=[_sample_pair(101), _sample_pair(101)],
        dev_rows=base_dev,
        gate={"min_train_pairs": 2, "min_train_tasks": 2, "min_dev_pairs": 1},
    )
    with pytest.raises(SystemExit, match="pair gate failed"):
        dpo_mod.load_pairs(bad_gate_dir)


def test_logp_shifted_positions_cross_entropy_and_alignment_guard(dpo_mod, monkeypatch) -> None:
    orig_tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return orig_tensor(*args, **kwargs)

    monkeypatch.setattr(dpo_mod.torch, "tensor", cpu_tensor)

    fixed_logits = torch.tensor(
        [
            [0.2, 1.5, -0.3, 0.0, 0.1, 0.2, -1.0, 0.4, 0.0, 0.1],
            [-0.5, 0.1, 0.2, 2.0, -0.1, 0.3, 0.0, -0.4, 0.5, 0.2],
        ],
        dtype=torch.float16,
    )
    seen = {}

    class FakeCausalModel:
        def __call__(self, *, input_ids, logits_to_keep):
            seen["input_ids"] = input_ids
            seen["positions"] = logits_to_keep.tolist()
            # Slice to match the number of kept positions
            return SimpleNamespace(logits=fixed_logits[: logits_to_keep.numel()].unsqueeze(0))

    example = {"input_ids": [7, 4, 1, 3], "labels": [-100, -100, 1, 3]}
    score = dpo_mod.logp(FakeCausalModel(), example)
    assert seen["positions"] == [1, 2]
    expected = -F.cross_entropy(fixed_logits.float(), orig_tensor([1, 3]))
    assert torch.isclose(score, expected, atol=1e-5)

    # Misaligned label != input_ids[pos + 1]
    bad_align = {"input_ids": [7, 4, 1, 3], "labels": [-100, -100, 9, 3]}
    with pytest.raises(SystemExit, match="label/ids alignment broken"):
        dpo_mod.logp(FakeCausalModel(), bad_align)

    # All-ignored labels
    empty_labels = {"input_ids": [7, 4, 1, 3], "labels": [-100, -100, -100, -100]}
    with pytest.raises(SystemExit, match="label/ids alignment broken"):
        dpo_mod.logp(FakeCausalModel(), empty_labels)


def test_evaluate_caches_duplicate_examples_and_summarize_computes_metrics(dpo_mod, monkeypatch) -> None:
    calls = []

    def fake_logp(_model, ex):
        calls.append(tuple(ex["input_ids"]))
        val = -0.2 if ex["input_ids"][-1] == 4 else -0.8
        return torch.tensor(val)

    monkeypatch.setattr(dpo_mod, "logp", fake_logp)

    class FakeModel:
        def eval(self):
            return self

    pairs = [_sample_pair(1), _sample_pair(1)]
    rows = dpo_mod.evaluate(FakeModel(), pairs, "dev")
    assert len(rows) == 2
    assert len(calls) == 2  # only 1 chosen + 1 rejected computed despite 2 identical pairs
    assert rows[0]["margin"] == pytest.approx(0.6)

    before = [
        {"chosen": -0.4, "rejected": -0.3, "margin": -0.1},
        {"chosen": -0.2, "rejected": -0.5, "margin": 0.3},
    ]
    after = [
        {"chosen": -0.3, "rejected": -0.6, "margin": 0.3},
        {"chosen": -0.25, "rejected": -0.7, "margin": 0.45},
    ]
    summary = dpo_mod.summarize(before, after)
    assert summary["initial_wins"] == 1
    assert summary["wins"] == 2
    assert summary["win_flips"] == 1
    assert summary["mean_margin"] == pytest.approx(0.375)
    assert summary["margin_delta"] == pytest.approx(0.275)
    assert summary["chosen_logp_delta"] == pytest.approx(0.025)
    assert summary["rejected_logp_delta"] == pytest.approx(-0.25)
