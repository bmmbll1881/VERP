"""Six-task paired local NF4 eval: frozen SFT-669 (m0) vs SFT-669+DPO (a2).

The DPO adapter produced by dpo_final669.py is trained on top of the SFT-669
adapter (base -> SFT669 -> DPO), so a2 is obtained by stacking both adapters on
the raw base, while m0 is the raw base with only the SFT-669 adapter. Both arms
are the same frozen base and differ only by the DPO delta, which is the exact
paired comparison the acceptance gate requires.

Usage (WSL, verp-env python):
  python eval_dpo_final669.py --preflight
  python eval_dpo_final669.py --out OUT --dpo-adapter DIR [--base DIR] [--sft-adapter DIR]
"""
from contextlib import contextmanager
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from peft import PeftModel, prepare_model_for_kbit_training

from nf4_branch_server import NF4Model
from shopping_grpo.evaluation.rollout import OpenAIChatClient, append_jsonl, collect_for_task
from shopping_grpo.evaluation.summary import _is_strict_success, summarize_trajectories

ROOT = Path(__file__).resolve().parents[1]
BASE_REV = "15852e8c16360a2fea060d615a32b45270f8a8fc"
DEFAULT_BASE = Path.home() / f".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/{BASE_REV}"
DEFAULT_SFT = ROOT / "arms/sft-full/kaggle-out/draft-final-669/adapter"  # SFT-669 (965b3095)
DEFAULT_MERGED = Path.home() / "verp-merged"
DEFAULT_SHOP = Path.home() / "verp-branch/shop_env"
DEFAULT_SIM_BIN = Path.home() / "verp-branch/sim-env/bin/python"
PAIRS = ROOT / "arms/grpo/sft669-concurrent-nov24/verified/dev-pairs.jsonl"
SFT_W_SHA = "965b3095672a5286289bea4cd13d2035e9784aa13c5a153f6fa248196e590f99"
SEED = 20261121
OPTIONS = {
    "temperature": 0.7, "top_p": 1.0, "max_tokens": 512,
    "context_window": 24576, "observation_token_budget": 1536,
}
SIMULATOR = "http://127.0.0.1:5700"
MAX_STEPS = 30
EXPECTED_TASKS = 6


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def save(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def freeze(out, pool_dir):
    """Deterministic held-out six tasks, disjoint from SFT-669 preference pools and all eval sets."""
    source = ROOT / "upstream/data/grpo/validation.jsonl"
    final = ROOT / "upstream/data/evaluation/tasks.jsonl"
    grpo_train = ROOT / "upstream/data/grpo/train.jsonl"
    pools = json.loads((ROOT / "kaggle-assets/tasks.json").read_text(encoding="utf-8"))
    excluded = set()
    for p in (final, grpo_train):
        if p.is_file():
            excluded |= {r["task_id"] for r in read_rows(p)}
    for key in ("train", "dev"):
        excluded |= set(pools.get(key, []))
    for split in ("train", "dev"):
        excluded |= {r["task_id"] for r in read_rows(PAIRS.parent / f"{split}-pairs.jsonl")}
    candidates = {r["task_id"] for r in read_rows(source)} - excluded
    ordering = sorted(candidates, key=lambda t: hashlib.sha256(f"{SEED}:{t}".encode()).digest())
    if len(ordering) < EXPECTED_TASKS:
        raise ValueError(f"Only {len(ordering)} eligible held-out tasks")
    tasks = [{"task_id": t, "seed": SEED + i} for i, t in enumerate(ordering[:EXPECTED_TASKS])]
    Path(out).mkdir(parents=True, exist_ok=True)
    save(Path(out) / "tasks.json", {"selection": f"first six by sha256('{SEED}:task')", "tasks": tasks})
    print(f"FROZEN {tasks}", flush=True)
    return tasks, ordering


def rollout_client(backend):
    return OpenAIChatClient(
        model="verp-sft", base_url="http://localhost/v1", api_key="EMPTY", **OPTIONS,
        transport=lambda _url, payload, _headers, _timeout: backend.complete(payload),
        token_counter=lambda messages, tools: backend.tokenize({"messages": messages, "tools": tools}).input_ids.shape[-1],
        observation_token_counter=lambda text: backend.tokenize({"prompt": text}).input_ids.shape[-1],
    )


def run_rollouts(out, backend, tasks):
    client = rollout_client(backend)
    result = {}
    for index, task in enumerate(tasks):
        for arm in (("m0", "a2") if index % 2 == 0 else ("a2", "m0")):
            backend.model.set_adapter(arm)
            torch.manual_seed(task["seed"])
            row = collect_for_task(task, client, base_url=SIMULATOR, max_steps=MAX_STEPS)
            row["generation_seed"] = task["seed"]
            append_jsonl(Path(out) / f"{arm}-trajectories.jsonl", [row])
            print(f"RESULT {arm} {task['task_id']} {row['status']} {row['final_reward']} {row['error']}", flush=True)
    for arm in ("m0", "a2"):
        rows = read_rows(Path(out) / f"{arm}-trajectories.jsonl")
        result[arm] = summarize_trajectories([t["task_id"] for t in tasks], rows)
        result[arm]["rows"] = [
            {
                "task_id": r["task_id"], "seed": r["generation_seed"], "status": r["status"],
                "steps": len(r["steps"]), "strict_success": _is_strict_success(r),
                "final_reward": r["final_reward"],
                "reward_detail": (r.get("terminal_result") or {}).get("reward_detail"),
                "error": r["error"], "release_error": r["release_error"],
            }
            for r in rows
        ]
    save(Path(out) / "comparison.json", result)
    return result


def score_pairs(out, backend):
    model = prepare_model_for_kbit_training(backend.model, use_gradient_checkpointing=False).eval()
    model.config.use_cache = False

    @torch.inference_mode()
    def logp(example):
        ids = torch.tensor([example["input_ids"]], device="cuda")
        labels = torch.tensor(example["labels"][1:], device="cuda")
        pos = torch.where(labels != -100)[0]
        assert pos.numel() > 0 and torch.equal(ids[0, pos + 1], labels[pos])
        logits = model(input_ids=ids, logits_to_keep=pos).logits[0].float()
        return -torch.nn.functional.cross_entropy(logits, labels[pos]).item()

    for i, pair in enumerate(read_rows(PAIRS)):
        scores = {"task_id": pair["task_id"], "pair_index": i, "source_ids": pair.get("source_ids", [])}
        for arm in ("m0", "a2"):
            model.set_adapter(arm)
            scores[arm] = {side: logp(pair[side]) for side in ("chosen", "rejected")}
            scores[arm]["margin"] = scores[arm]["chosen"] - scores[arm]["rejected"]
        append_jsonl(Path(out) / "dev-side-logp.jsonl", [scores])
    rows = read_rows(Path(out) / "dev-side-logp.jsonl")
    summary = {
        "arm": {
            arm: {
                "mean_margin": sum(r[arm]["margin"] for r in rows) / len(rows),
                "wins": sum(r[arm]["margin"] > 0 for r in rows),
                "mean_chosen": sum(r[arm]["chosen"] for r in rows) / len(rows),
            }
            for arm in ("m0", "a2")
        },
        "margin_delta": (sum(r["a2"]["margin"] for r in rows) - sum(r["m0"]["margin"] for r in rows)) / len(rows),
        "win_flips": sum(r["m0"]["margin"] <= 0 < r["a2"]["margin"] for r in rows),
        "chosen_logp_delta": (sum(r["a2"]["chosen"] for r in rows) - sum(r["m0"]["chosen"] for r in rows)) / len(rows),
    }
    save(Path(out) / "dev-summary.json", summary)
    print("DEV " + json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


@contextmanager
def running_simulator(out, shop, sim_python, port=5700):
    env = {
        **os.environ, "SHOP_ENVIRONMENT_VERSION": "shopsimulator-environment-v2.1",
        "SHOP_ENV_CONFIG": str(shop / "configs/environment.json"),
        "SHOP_SEARCH_INDEX": str(shop / "search_engine/products.sqlite3"),
        "SHOP_MAX_STEPS": "35", "SHOPSIM_PORT": str(port), "SHOPSIM_ENV_SLOTS": "1",
    }
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))
    with open(Path(out) / "shop.log", "w", encoding="utf-8") as log:
        server = subprocess.Popen([sim_python, "pack_api.py"], cwd=shop / "shop_env", env=env,
                                  stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                if server.poll() is not None:
                    raise RuntimeError(f"Simulator exited: {server.returncode}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("Simulator readiness timeout")
            yield
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=15)


def validate_args(base, sft, dpo, shop, sim_bin):
    checks = {
        "base_config": (base / "config.json").is_file(),
        "sft_weights": (sft / "adapter_model.safetensors").is_file(),
        "dpo_adapter_config": (dpo / "adapter_config.json").is_file(),
        "dpo_weights": (dpo / "adapter_model.safetensors").is_file(),
        "shop_index": (shop / "search_engine/products.sqlite3").is_file(),
        "sim_python": sim_bin.is_file(),
    }
    if checks["sft_weights"] and sha(sft / "adapter_model.safetensors") != SFT_W_SHA:
        checks["sft_weights"] = False
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--dpo-adapter")
    ap.add_argument("--base", default=str(DEFAULT_BASE))
    ap.add_argument("--sft-adapter", default=str(DEFAULT_SFT))
    ap.add_argument("--shop", default=str(DEFAULT_SHOP))
    ap.add_argument("--sim-python", default=str(DEFAULT_SIM_BIN))
    args = ap.parse_args()

    base = Path(args.base).expanduser().absolute()
    sft = Path(args.sft_adapter).expanduser().absolute()
    shop = Path(args.shop).expanduser().absolute()
    sim_bin = Path(args.sim_python).expanduser().absolute()
    dpo = Path(args.dpo_adapter).expanduser().absolute() if args.dpo_adapter else None

    checks = validate_args(base, sft, dpo, shop, sim_bin) if dpo else validate_args(base, sft, base, shop, sim_bin)
    if not dpo:
        checks.pop("dpo_adapter_config"); checks.pop("dpo_weights")
    print("PREFLIGHT " + json.dumps(checks), flush=True)
    print("CUDA " + str(torch.cuda.is_available()) + " " + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""), flush=True)
    print("TASKS " + json.dumps(freeze(Path("/tmp/eval669-freeze"), ROOT / "kaggle-assets")[0]), flush=True)
    if args.preflight:
        ok = all(v for v in checks.values()) and torch.cuda.is_available()
        print("PREFLIGHT_RESULT " + ("PASS" if ok else "FAIL"), flush=True)
        return 0 if ok else 2

    if not dpo or not all(checks.values()):
        raise SystemExit("preflight failed; refusing to run")
    out = Path(args.out).expanduser().absolute()
    out.mkdir(parents=True)
    tasks, _ = freeze(out, ROOT / "kaggle-assets")
    evidence = {
        "purpose": "paired local NF4 six-task check: SFT-669 (m0) vs SFT-669+DPO (a2)",
        "tasks": tasks,
        "generation": {**OPTIONS, "max_steps": MAX_STEPS, "seed_reset_per_rollout": True},
        "base_snapshot": base.name,
        "sft_weights_sha256": sha(sft / "adapter_model.safetensors"),
        "dpo_weights_sha256": sha(dpo / "adapter_model.safetensors"),
        "reward_contract": "shopsimulator-reward-v3",
        "simulator_index_sha256": sha(shop / "search_engine/products.sqlite3"),
        "packages": {n: version(n) for n in ("torch", "transformers", "peft", "bitsandbytes")},
        "gpu": torch.cuda.get_device_name(0),
    }
    save(out / "manifest.json", evidence)
    backend = NF4Model(base, SEED, prefill_chunk_size=1024)
    backend.model = PeftModel.from_pretrained(backend.model, str(sft), adapter_name="m0",
                                               is_trainable=False, local_files_only=True)
    backend.model.load_adapter(str(dpo), adapter_name="a2")
    backend.model = backend.model.eval()
    print(f"LOADED {backend.model.active_adapters}", flush=True)
    with running_simulator(out, shop, sim_bin):
        comparison = run_rollouts(out, backend, tasks)
    dev = score_pairs(out, backend)
    save(out / "result.json", {
        "comparison": comparison, "dev": dev,
        "gate": {
            "online_no_regression": (
                comparison["a2"]["strict_success_rate"] >= comparison["m0"]["strict_success_rate"]
                and comparison["a2"]["mean_final_reward"] >= comparison["m0"]["mean_final_reward"]
            ),
            "dev_margin_up": dev["margin_delta"] > 0,
            "chosen_logp_not_collapsed": dev["chosen_logp_delta"] >= -0.1,
        },
    })
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
