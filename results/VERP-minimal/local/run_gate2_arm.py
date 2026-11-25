"""Run one frozen Gate 2 arm in its own model and simulator process."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from eval_gate2_paired import CANARY16, DEV16, ROOT, frozen_panel

BASE_REV = "15852e8c16360a2fea060d615a32b45270f8a8fc"
WEIGHTS = {
    "dpo-v1": "75377f13cd4d855271042d57e9e0d7cd7ed227f70b0848e5baa147c8384efec2",
    "rsi": "eea0300fe41fedf651b09b56929c874f4f35490bf1002d6cbb59885234b767df",
}
OPTIONS = dict(temperature=0.0, top_p=1.0, max_tokens=512,
               context_window=24576, context_safety_margin=512,
               context_compaction_enable=False, observation_token_budget=1536,
               observation_detail_token_budget=4096, observation_generic_token_budget=768,
               observation_search_top_k=20)
REWARD = "shopsimulator-reward-v3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=WEIGHTS)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--shop", type=Path)
    parser.add_argument("--sim-python", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    tasks = frozen_panel(DEV16, CANARY16)
    frozen = json.loads(CANARY16.with_name("frozen_ids.json").read_text(encoding="utf-8"))
    panel_ids = {str(row["task_id"]) for row in tasks}
    redlines = set(frozen["all_frozen_ids"])
    if (len(redlines) != 240 or frozen["missing_sources"] or not panel_ids <= redlines
            or set(frozen["splits"]["dev16"]) != {str(row["task_id"]) for row in tasks[:16]}
            or set(frozen["splits"]["canary16"]) != {str(row["task_id"]) for row in tasks[16:]}):
        parser.error("Frozen redlines do not match the complete Gate 2 panel")
    weight_hash = hashlib.sha256()
    with (args.adapter / "adapter_model.safetensors").open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            weight_hash.update(block)
    digest = weight_hash.hexdigest()
    if digest != WEIGHTS[args.arm] or not (args.adapter / "adapter_config.json").is_file():
        parser.error("Adapter hash or config check failed")
    protocol = {**OPTIONS, "max_steps": 35, "reward_contract": REWARD}
    manifest = dict(arm=args.arm, weights_sha256=digest, tasks=tasks, protocol=protocol)
    if args.preflight:
        print(f"PASS arm={args.arm} tasks={len(tasks)} weights={digest} protocol={protocol}")
        return
    if (not args.base or args.base.name != BASE_REV or not (args.base / "config.json").is_file()
            or not args.shop or not (args.shop / "search_engine/products.sqlite3").is_file()
            or not args.sim_python or not args.sim_python.is_file()):
        parser.error("Frozen base snapshot, ShopSimulator index and simulator Python are required")

    sys.path.insert(0, str(ROOT / "server-assets/src"))
    import torch
    from peft import PeftModel
    from eval_dpo_final669 import running_simulator
    from nf4_branch_server import NF4Model
    from shopping_grpo.evaluation.rollout import OpenAIChatClient, append_jsonl, collect_for_task

    args.out.mkdir(parents=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    backend = NF4Model(args.base, tasks[0]["seed"], prefill_chunk_size=1024)
    backend.model = PeftModel.from_pretrained(
        backend.model, str(args.adapter), is_trainable=False, local_files_only=True,
    ).eval()
    client = OpenAIChatClient(
        model=args.arm, base_url="http://localhost/v1", api_key="EMPTY", **OPTIONS,
        transport=lambda _url, payload, _headers, _timeout: backend.complete(payload),
        token_counter=lambda messages, tools: backend.tokenize(
            {"messages": messages, "tools": tools}).input_ids.shape[-1],
        observation_token_counter=lambda prompt: backend.tokenize({"prompt": prompt}).input_ids.shape[-1],
    )
    with running_simulator(args.out, args.shop.resolve(), args.sim_python.resolve()):
        for task in tasks:
            torch.manual_seed(task["seed"])
            row = collect_for_task(task, client, max_steps=35)
            row.update(arm=args.arm, generation_seed=task["seed"])
            append_jsonl(args.out / "trajectories.jsonl", [row])
            detail = (row.get("terminal_result") or {}).get("reward_detail") or {}
            if (row.get("error") or row.get("release_error")
                    or row["initial_result"].get("environment_version") != "shopsimulator-environment-v2.1"
                    or (row["done"] and detail.get("reward_version") != REWARD)):
                raise RuntimeError(f"Invalid rollout for task {task['task_id']}")
            print(f"RESULT {args.arm} {task['task_id']} {row['status']} {row['final_reward']}", flush=True)


if __name__ == "__main__":
    main()
