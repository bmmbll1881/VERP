"""Unit tests for paired evaluation, decision gates, frozen data isolation, and secret hygiene."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VERP_MINIMAL = REPO_ROOT / "results" / "VERP-minimal"
EVAL_GATE2_PATH = VERP_MINIMAL / "local" / "eval_gate2_paired.py"
EVAL_DPO_PATH = VERP_MINIMAL / "local" / "eval_dpo_final669.py"
FROZEN_IDS_PATH = VERP_MINIMAL / "arms" / "grpo" / "rsi-step3" / "frozen_ids.json"
TRAIN_PAIRS_PATH = VERP_MINIMAL / "server-assets" / "dpo-final669-inputs" / "pairs" / "train-pairs.jsonl"
TRAJ_PATH = VERP_MINIMAL / "arms" / "grpo" / "final-clean-v1" / "trajectories.jsonl"
CHECK_SECRETS_PATH = REPO_ROOT / "scripts" / "check_secrets.py"


@pytest.fixture(scope="module")
def gate2_mod(module_loader):
    return module_loader(EVAL_GATE2_PATH, "verp_test_eval_gate2_paired")


@pytest.fixture(scope="module")
def eval_dpo_mod(module_loader, stub_factory):
    stubs = {
        "peft": stub_factory("peft", PeftModel=object, prepare_model_for_kbit_training=object),
        "nf4_branch_server": stub_factory("nf4_branch_server", NF4Model=object),
        "shopping_grpo.evaluation.rollout": stub_factory("shopping_grpo.evaluation.rollout"),
        "shopping_grpo.evaluation.summary": stub_factory("shopping_grpo.evaluation.summary"),
    }
    return module_loader(EVAL_DPO_PATH, "verp_test_eval_dpo_final669", stubs=stubs)


def test_gate2_check_decisions_and_mcnemar_symmetry(gate2_mod) -> None:
    gate2_mod.check_decisions()
    assert gate2_mod.mcnemar_exact_p(5, 1) == pytest.approx(0.21875)
    assert gate2_mod.mcnemar_exact_p(1, 5) == pytest.approx(0.21875)
    assert gate2_mod.mcnemar_exact_p(0, 0) == pytest.approx(1.0)


def test_gate2_normalize_action_signature_and_split_consistency(gate2_mod) -> None:
    rec = {
        "task_id": 123,
        "final_reward": 0.60,
        "steps": [
            {"tool_call": {"function": {"name": "search_products", "arguments": '{"q":"mug"}'}}},
        ]
        * 35,
        "blocked_tool_calls": [{"reason": "invalid"}],
        "terminal_result": {
            "reward_detail": {
                "reward_valid": True,
                "reward_version": "shopsimulator-reward-v3",
                "reward_type": "partial_alternative_purchase",
                "hard_gates": {"budget": {"verifiable": True, "passed": False}},
                "evidence": {
                    "preference_scoring": {
                        "dimensions": {"key_options": {"active": True, "score": 0.75}}
                    }
                },
            }
        },
    }
    norm = gate2_mod.normalize(rec)
    assert norm["task_id"] == "123"
    assert norm["strict"] is False
    assert norm["purchase"] is True
    assert norm["blocked"] == 1
    assert norm["steps"] == 35
    assert norm["drift"] is True
    assert norm["budget_violation"] is True
    assert norm["key_options_score"] == pytest.approx(0.75)
    assert norm["actions"][0] == 'search_products|{"q":"mug"}'

    assert gate2_mod.split_consistency({"dev-16": {"reward_delta": 0.05}, "canary-16": {"reward_delta": 0.0}}) == "dev_only_gain"
    assert gate2_mod.split_consistency({"dev-16": {"reward_delta": 0.0}, "canary-16": {"reward_delta": 0.05}}) == "canary_only_gain"
    assert gate2_mod.split_consistency({"dev-16": {"reward_delta": 0.05}, "canary-16": {"reward_delta": 0.02}}) == "consistent"
    assert gate2_mod.split_consistency({"dev-16": {"reward_delta": 0.05}}) == "unavailable"


def test_eval_dpo_validate_args_and_field_total(eval_dpo_mod, tmp_path: Path) -> None:
    base = tmp_path / "base"
    sft = tmp_path / "sft"
    dpo = tmp_path / "dpo"
    shop = tmp_path / "shop"
    sim = tmp_path / "sim_python"

    for d in (base, sft, dpo, shop / "search_engine"):
        d.mkdir(parents=True, exist_ok=True)
    (base / "config.json").write_text("{}", encoding="utf-8")
    (sft / "adapter_model.safetensors").write_bytes(b"wrong-sft-weights")
    (dpo / "adapter_config.json").write_text("{}", encoding="utf-8")
    (dpo / "adapter_model.safetensors").write_bytes(b"dpo")
    (shop / "search_engine" / "products.sqlite3").write_bytes(b"db")
    sim.write_bytes(b"py")

    checks = eval_dpo_mod.validate_args(base, sft, dpo, shop, sim)
    assert checks["base_config"] is True
    assert checks["sft_weights"] is False  # SHA mismatch rejected
    assert checks["dpo_adapter_config"] is True
    assert checks["dpo_weights"] is True
    assert checks["shop_index"] is True
    assert checks["sim_python"] is True

    rows = [{"a2": {"margin": 0.2}}, {"a2": {"margin": 0.5}}]
    assert eval_dpo_mod.field_total(rows, "a2", "margin") == pytest.approx(0.7)


def test_frozen_ids_and_train_pairs_isolation() -> None:
    frozen = json.loads(FROZEN_IDS_PATH.read_text(encoding="utf-8"))["all_frozen_ids"]
    frozen_set = {str(x) for x in frozen}
    assert len(frozen) == 240
    assert len(frozen_set) == 240

    train_rows = [
        json.loads(line)
        for line in TRAIN_PAIRS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_task_ids = {str(r["task_id"]) for r in train_rows}
    assert train_task_ids.isdisjoint(frozen_set)


def test_check_secrets_script_and_rules(module_loader) -> None:
    mod = module_loader(CHECK_SECRETS_PATH, "verp_test_check_secrets")
    assert mod.is_forbidden_env_path(".env") is True
    assert mod.is_forbidden_env_path("4080s.env") is True
    assert mod.is_forbidden_env_path("prod.env.local") is True
    assert mod.is_forbidden_env_path(".env.example") is False
    assert mod.is_forbidden_env_path("README.md") is False

    fake_token = "ghp_" + ("A" * 24)
    findings = mod.scan_text(f"TOKEN={fake_token}\n", "dummy.txt")
    assert len(findings) == 1
    assert "gh_token" in findings[0]
    assert fake_token not in findings[0]

    assert mod.check_repo(REPO_ROOT) == []


@pytest.mark.skipif(not TRAJ_PATH.is_file(), reason="gitignored Final-200 trajectories not present")
def test_gate2_self_test_cli_reproduces_archived_final200() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(EVAL_GATE2_PATH), "--self-test"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "joint_pass=126 joint_fail=68 pos=5 neg=1 p=0.218750" in proc.stdout
