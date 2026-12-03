"""Unit tests for GRPO-v1 training, NF4 message parsing, and 3-arm eval helpers."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
VERP_MINIMAL = REPO_ROOT / "results" / "VERP-minimal"
LOCAL_DIR = VERP_MINIMAL / "local"
GRPO_PATH = LOCAL_DIR / "grpo_v1.py"
NF4_PATH = LOCAL_DIR / "nf4_branch_server.py"
EVAL_GRPO_CLEAN_PATH = LOCAL_DIR / "eval_grpo_v1_clean.py"
FROZEN_IDS_PATH = VERP_MINIMAL / "arms" / "grpo" / "rsi-step3" / "frozen_ids.json"


@pytest.fixture(scope="module")
def grpo_mod(module_loader, stub_factory):
    def _read_rows(path):
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

    stubs = {
        "peft": stub_factory("peft", PeftModel=object, prepare_model_for_kbit_training=object),
        "transformers": stub_factory(
            "transformers",
            AutoModelForMultimodalLM=object,
            AutoProcessor=object,
            BitsAndBytesConfig=object,
        ),
        "batched_rollout": stub_factory(
            "batched_rollout",
            collect_batch_trajectories=object,
            running_simulator_slots=object,
        ),
        "eval_dpo_final669": stub_factory(
            "eval_dpo_final669",
            DEFAULT_BASE=Path("/tmp/base"),
            DEFAULT_SFT=Path("/tmp/sft"),
            DEFAULT_SHOP=Path("/tmp/shop"),
            DEFAULT_SIM_BIN=Path("/tmp/sim"),
            ROOT=VERP_MINIMAL,
            SFT_W_SHA="0" * 64,
            append_jsonl=lambda *args, **kwargs: None,
            read_rows=_read_rows,
        ),
        "nf4_branch_server": stub_factory("nf4_branch_server", parse_message=lambda x: {"content": x}),
        "shopping_grpo.environment.actions": stub_factory("shopping_grpo.environment.actions"),
        "shopping_grpo.environment.client": stub_factory("shopping_grpo.environment.client"),
        "shopping_grpo.environment.observation": stub_factory("shopping_grpo.environment.observation"),
        "shopping_grpo.environment.tools": stub_factory("shopping_grpo.environment.tools", SHOP_TOOL_SCHEMAS=[]),
        "shopping_grpo.evaluation.rollout": stub_factory(
            "shopping_grpo.evaluation.rollout",
            MAX_BLOCKED_TOOL_CALLS=3,
        ),
        "shopping_grpo.evaluation.summary": stub_factory("shopping_grpo.evaluation.summary"),
        "shopping_grpo.training.sft.dataset": stub_factory(
            "shopping_grpo.training.sft.dataset",
            IGNORE_INDEX=-100,
        ),
    }
    return module_loader(GRPO_PATH, "verp_test_grpo_v1", stubs=stubs)


@pytest.fixture(scope="module")
def nf4_mod(module_loader, stub_factory):
    stubs = {
        "transformers": stub_factory(
            "transformers",
            AutoModelForMultimodalLM=object,
            AutoProcessor=object,
            BitsAndBytesConfig=object,
        ),
        "shopping_grpo.training.sft.dataset": stub_factory(
            "shopping_grpo.training.sft.dataset",
            normalize_messages_for_chat_template=lambda msgs: msgs,
        ),
    }
    return module_loader(NF4_PATH, "verp_test_nf4_branch_server", stubs=stubs)


@pytest.fixture(scope="module")
def eval_grpo_mod(module_loader, stub_factory):
    stubs = {
        "peft": stub_factory("peft", PeftModel=object),
        "batched_rollout": stub_factory(
            "batched_rollout",
            collect_batch_trajectories=object,
            running_simulator_slots=object,
        ),
        "eval_dpo_final669": stub_factory(
            "eval_dpo_final669",
            DEFAULT_BASE=Path("/tmp/base"),
            DEFAULT_SHOP=Path("/tmp/shop"),
            DEFAULT_SIM_BIN=Path("/tmp/sim"),
            NF4Model=object,
            ROOT=VERP_MINIMAL,
            SEED=20261121,
            append_jsonl=object,
            read_rows=object,
            save=object,
            sha=object,
            summarize_trajectories=object,
            version=object,
        ),
        "shopping_grpo.evaluation.rollout": stub_factory("shopping_grpo.evaluation.rollout"),
        "shopping_grpo.evaluation.summary": stub_factory("shopping_grpo.evaluation.summary"),
    }
    return module_loader(EVAL_GRPO_CLEAN_PATH, "verp_test_eval_grpo_v1_clean", stubs=stubs)


@pytest.mark.skipif(not GRPO_PATH.is_file(), reason="gitignored grpo_v1.py not present")
def test_compute_token_logps_cpu_and_gradient(grpo_mod) -> None:
    logits_param = torch.tensor(
        [
            [0.4, -0.2, 1.1, 0.0, 0.3],
            [1.0, 0.2, -0.5, 0.8, -0.1],
            [-0.3, 0.7, 0.2, 0.1, 1.5],
        ],
        dtype=torch.float16,
    ).requires_grad_(True)

    class FakeModel:
        def __call__(self, *, input_ids, logits_to_keep):
            assert input_ids.shape == (1, 5)
            assert logits_to_keep.tolist() == [1, 2, 3]
            return SimpleNamespace(logits=logits_param.unsqueeze(0))

    input_ids = torch.tensor([[0, 1, 2, 3, 4]])
    positions = torch.tensor([1, 2, 3])
    target_ids = torch.tensor([2, 0, 4])

    logps = grpo_mod.compute_token_logps(FakeModel(), input_ids, positions, target_ids)
    assert logps.dtype == torch.float32
    assert logps.shape == (3,)
    expected = -F.cross_entropy(logits_param.float(), target_ids, reduction="none")
    assert torch.allclose(logps, expected, atol=1e-5)

    logps.sum().backward()
    assert logits_param.grad is not None and logits_param.grad.abs().sum().item() > 0


@pytest.mark.skipif(not GRPO_PATH.is_file(), reason="gitignored grpo_v1.py not present")
def test_load_and_sample_tasks_enforces_240_frozen_isolation(grpo_mod, tmp_path: Path) -> None:
    frozen_payload = json.loads(FROZEN_IDS_PATH.read_text(encoding="utf-8"))
    frozen_ids = frozen_payload["all_frozen_ids"]
    assert len(frozen_ids) == 240

    max_frozen = max(int(x) for x in frozen_ids)
    eligible_ids = list(range(max_frozen + 1, max_frozen + 13))
    train_rows = [{"task_id": tid} for tid in frozen_ids[:5] + eligible_ids]
    train_path = tmp_path / "train.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")

    sampled_a, returned_frozen = grpo_mod.load_and_sample_tasks(train_path, FROZEN_IDS_PATH, num_tasks=6, seed=20261128)
    sampled_b, _ = grpo_mod.load_and_sample_tasks(train_path, FROZEN_IDS_PATH, num_tasks=6, seed=20261128)
    assert len(returned_frozen) == 240
    assert [r["task_id"] for r in sampled_a] == [r["task_id"] for r in sampled_b]
    assert len(sampled_a) == 6
    assert {str(r["task_id"]) for r in sampled_a}.isdisjoint(returned_frozen)

    # Reject corrupted frozen_ids count
    bad_frozen = tmp_path / "bad_frozen.json"
    bad_frozen.write_text(json.dumps({"all_frozen_ids": frozen_ids[:10]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="240 frozen IDs"):
        grpo_mod.load_and_sample_tasks(train_path, bad_frozen, num_tasks=4, seed=1)

    # Reject insufficient eligible tasks
    with pytest.raises(SystemExit, match="eligible tasks"):
        grpo_mod.load_and_sample_tasks(train_path, FROZEN_IDS_PATH, num_tasks=50, seed=1)


@pytest.mark.skipif(not GRPO_PATH.is_file(), reason="gitignored grpo_v1.py not present")
def test_save_policy_adapter_flattens_nested_policy_dir(grpo_mod, tmp_path: Path) -> None:
    class FakePeftModel:
        def save_pretrained(self, out_dir: str, safe_serialization: bool = True, selected_adapters=None) -> None:
            assert safe_serialization is True
            assert selected_adapters == ["policy"]
            nested = Path(out_dir) / "policy"
            nested.mkdir(parents=True, exist_ok=True)
            (nested / "adapter_config.json").write_text("{}", encoding="utf-8")
            (nested / "adapter_model.safetensors").write_bytes(b"weights")

    out_dir = tmp_path / "epoch-1" / "adapter"
    grpo_mod.save_policy_adapter(FakePeftModel(), out_dir)
    assert (out_dir / "adapter_config.json").is_file()
    assert (out_dir / "adapter_model.safetensors").is_file()
    assert not (out_dir / "policy").exists()


def test_dr_grpo_zero_variance_filter_and_kl_invariants() -> None:
    # Low-variance group (std < 0.05) should be filtered; high-variance group keeps centered unscaled advantages
    low_var = [0.50, 0.52, 0.50, 0.50]
    assert statistics.pstdev(low_var) < 0.05

    rewards = [1.0, 0.55, 0.0, 0.0]
    r_mean = statistics.mean(rewards)
    assert statistics.pstdev(rewards) >= 0.05
    advs = [r - r_mean for r in rewards]
    assert sum(advs) == pytest.approx(0.0, abs=1e-12)

    # Schulman KL approximation: exp(ref - new) - (ref - new) - 1 >= 0
    ref_logps = torch.tensor([-0.3, -1.2, -0.7])
    same_kl = torch.exp(ref_logps - ref_logps) - (ref_logps - ref_logps) - 1.0
    assert torch.allclose(same_kl, torch.zeros_like(same_kl), atol=1e-7)

    shifted = ref_logps + torch.tensor([0.4, -0.5, 0.1])
    ref_diff = ref_logps - shifted
    kl = torch.exp(ref_diff) - ref_diff - 1.0
    assert torch.all(kl >= 0.0)


@pytest.mark.skipif(not NF4_PATH.is_file(), reason="gitignored nf4_branch_server.py not present")
def test_nf4_branch_server_parse_message(nf4_mod) -> None:
    tool_output = (
        "Searching now.\n"
        "<tool_call><function=search_products>"
        "<parameter=query>blue shoes</parameter>"
        "<parameter=page>1</parameter>"
        "</function></tool_call><|im_end|>"
    )
    msg = nf4_mod.parse_message(tool_output)
    assert msg["role"] == "assistant"
    assert msg["content"] == "Searching now."
    assert len(msg["tool_calls"]) == 1
    fn = msg["tool_calls"][0]["function"]
    assert fn["name"] == "search_products"
    assert json.loads(fn["arguments"]) == {"query": "blue shoes", "page": "1"}

    plain = nf4_mod.parse_message("Final answer only.<|im_start|>user")
    assert plain == {"role": "assistant", "content": "Final answer only."}


@pytest.mark.skipif(not EVAL_GRPO_CLEAN_PATH.is_file(), reason="gitignored eval_grpo_v1_clean.py not present")
def test_eval_grpo_v1_clean_mcnemar_and_bootstrap_ci(eval_grpo_mod) -> None:
    assert eval_grpo_mod.exact_mcnemar_p(5, 1) == pytest.approx(0.21875)
    assert eval_grpo_mod.exact_mcnemar_p(2, 0) == pytest.approx(0.5)
    assert eval_grpo_mod.exact_mcnemar_p(0, 0) == pytest.approx(1.0)

    a = [1.0, 0.5, 0.8, 1.0, 0.2]
    b = [0.5, 0.5, 0.4, 0.6, 0.0]
    mean_a, lo_a, hi_a = eval_grpo_mod.paired_bootstrap_ci(a, b, n_boot=500, seed=20261128)
    mean_b, lo_b, hi_b = eval_grpo_mod.paired_bootstrap_ci(a, b, n_boot=500, seed=20261128)
    assert (mean_a, lo_a, hi_a) == (mean_b, lo_b, hi_b)
    assert lo_a <= mean_a <= hi_a
    assert mean_a == pytest.approx(0.3)
