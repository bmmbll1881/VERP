#!/usr/bin/env python3
"""Stage-1 redline check: freeze evaluation task ids and prove zero overlap.

Sources are the project's real artifacts, not generic data/eval paths:
  - Final-200 Clean   : arms/grpo/final-clean-audit/blind_map_20261124.json (positions keys)
  - dev-16            : arms/grpo/sft669-dev16-freeze.json (tasks[].task_id)
  - dev-11            : server-assets/dpo-final669-inputs/pairs/dev-pairs.jsonl
  - boundary pool 19  : 7 swapped-consistency flips + 12 SFT-stable-win tasks,
                        both hard-coded below with their provenance files
  - Canary-16         : does NOT exist yet; reported as MISSING, never silently skipped

Exit code 0 only when every checked training set is disjoint from every source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL200 = ROOT / "arms/grpo/final-clean-audit/blind_map_20261124.json"
DEV16 = ROOT / "arms/grpo/sft669-dev16-freeze.json"
DEV11 = ROOT / "server-assets/dpo-final669-inputs/pairs/dev-pairs.jsonl"
# SFT-669 kept 669 rows from this fixed input after tokenization.
SFT_TRAIN = ROOT / "arms/sft-full/dataset/train.jsonl"
SFT_TRAIN_SHA = "7abf6ef0ec933da20de066c080e2013c728581260d9a9089d94b176d79a1ccf3"
SWAP_REPORT = ROOT / "arms/grpo/final-clean-audit/blind_gemini_200/run_20261125_swap/swap_consistency_report.json"
SWAP_PROMPTS = ROOT / "arms/grpo/final-clean-audit/blind_gemini_200/run_20261125_swap/prompts"
STEP1_CALIB = ROOT / "arms/grpo/final-clean-audit/followup/rsi-step1-verifier/step1_calibration_report.md"

# 12 tasks with human attribution "SFT stable win" in step1_calibration_report.md
SFT_STABLE_WIN = ["984", "1705", "1848", "2105", "3557", "6380", "6781", "6868",
                  "7394", "11282", "14161", "16179"]
DPO_V1_SHA = "75377f13cd4d855271042d57e9e0d7cd7ed227f70b0848e5baa147c8384efec2"

TRAIN_SETS = {
    "v1_12": ROOT / "server-assets/dpo-final669-inputs/pairs/train-pairs.jsonl",
    "rsi_20": ROOT / "arms/grpo/rsi-step3/prepared/train-pairs.jsonl",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sft669_training_ids() -> set[str]:
    if not SFT_TRAIN.is_file() or sha256_file(SFT_TRAIN) != SFT_TRAIN_SHA:
        raise SystemExit("SFT-669 training input missing or SHA-256 mismatch")
    return {str(row["task_id"]) for row in load_jsonl(SFT_TRAIN)}


def final200_ids() -> set[str]:
    """blind_map positions maps task_id -> {"A": arm, "B": arm}; keys are the 200 ids."""
    data = load_json(FINAL200)
    positions = data["positions"]
    return {str(k) for k in positions}


def dev16_ids() -> set[str]:
    data = load_json(DEV16)
    return {str(t["task_id"]) for t in data["tasks"]}


def dev11_ids() -> set[str]:
    return {str(r["task_id"]) for r in load_jsonl(DEV11)}


def flip_ids() -> tuple[set[str], dict]:
    """agent_XX:item keys are NOT task ids. Map them through the swap prompt packs."""
    report = load_json(SWAP_REPORT)
    keys = report["non_tie"]["inconsistent_keys"]
    mapping = {}
    for path in sorted(SWAP_PROMPTS.glob("agent_*.json")):
        agent = path.stem
        for row in load_json(path):
            mapping[f"{agent}:{row['item']}"] = str(row["task_id"])
    found, missing = {}, []
    for key in keys:
        if key in mapping:
            found[key] = mapping[key]
        else:
            missing.append(key)
    if missing:
        raise SystemExit(f"flip key without task_id mapping: {missing}")
    return set(found.values()), found


def check_set(name: str, ids: set[str], redlines: dict[str, set[str]], raw_rows=None):
    hits = {}
    for source, frozen in redlines.items():
        overlap = sorted(ids & frozen, key=lambda x: (len(x), x))
        if overlap:
            hits[source] = overlap
    return {"name": name, "n": len(ids), "hits": hits}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "arms/grpo/rsi-step3/frozen_ids.json")
    ap.add_argument("--dpo-adapter", type=Path,
                    default=ROOT / "server-out/dpo-final669-evidence/adapter/adapter_model.safetensors")
    args = ap.parse_args()

    missing_sources = []
    redlines: dict[str, set[str]] = {}
    provenance = {}

    redlines["final200"], provenance["final200"] = final200_ids(), str(FINAL200.relative_to(ROOT))
    redlines["dev16"], provenance["dev16"] = dev16_ids(), str(DEV16.relative_to(ROOT))
    redlines["dev11"], provenance["dev11"] = dev11_ids(), str(DEV11.relative_to(ROOT))
    flips, flip_map = flip_ids()
    redlines["flip7"], provenance["flip7"] = flips, f"{SWAP_REPORT.relative_to(ROOT)} + prompts/"
    redlines["sft_stable12"], provenance["sft_stable12"] = set(SFT_STABLE_WIN), str(STEP1_CALIB.relative_to(ROOT))
    boundary = flips | set(SFT_STABLE_WIN)
    redlines["boundary19"], provenance["boundary19"] = boundary, "flip7 ∪ sft_stable12"

    canary = ROOT / "arms/grpo/rsi-step3/canary16-freeze.json"
    if canary.exists():
        tasks = load_json(canary)["tasks"]
        if isinstance(tasks, list):
            tasks = [task.get("task_id") if isinstance(task, dict) else task for task in tasks]
        if not isinstance(tasks, list) or any(
            type(task) not in (int, str) or not str(task).isascii() or not str(task).isdecimal()
            for task in tasks
        ):
            raise SystemExit("canary16 tasks must be a list of numeric task IDs")
        canary_ids = {str(int(task)) for task in tasks}
        if len(tasks) != 16 or len(canary_ids) != 16:
            raise SystemExit("canary16 requires exactly 16 distinct task IDs")
        excluded = {**redlines, "sft669_train_input": sft669_training_ids()}
        hits = check_set("canary16", canary_ids, excluded)["hits"]
        if hits:
            raise SystemExit(f"canary16 overlaps excluded tasks: {hits}")
        redlines["canary16"] = canary_ids
        provenance["canary16"] = str(canary.relative_to(ROOT))
        provenance["canary16_sft_exclusion"] = f"{SFT_TRAIN.relative_to(ROOT)} sha256={SFT_TRAIN_SHA}"
    else:
        missing_sources.append("canary16（门禁 2 的新 16 题验证集尚未冻结/不存在）")

    print("== 红线清单 ==")
    for name, ids in redlines.items():
        print(f"  {name:12s} n={len(ids):3d}  <- {provenance[name]}")
    print(f"  boundary19 ⊂ final200: {boundary <= redlines['final200']}")
    for name in missing_sources:
        print(f"  [MISSING] {name}")

    print("\n== 训练集零重叠检查 ==")
    failures = []
    for name, path in TRAIN_SETS.items():
        rows = load_jsonl(path)
        ids = [str(r["task_id"]) for r in rows]
        dup_tasks = {k: v for k, v in Counter(ids).items() if v > 1}
        step_keys = Counter()
        for r in rows:
            step_keys[(str(r["task_id"]), str(r.get("message_index", r.get("assistant_index", ""))))] += 1
        dup_steps = {f"{t}@{m}": c for (t, m), c in step_keys.items() if c > 1}
        result = check_set(name, set(ids), redlines)
        status = "PASS" if not result["hits"] else "FAIL"
        print(f"  [{status}] {name}: {len(rows)} 对 / {len(set(ids))} 任务 | 重复 task={dup_tasks or '无'} "
              f"| 重复 step={dup_steps or '无'}")
        for source, overlap in result["hits"].items():
            print(f"         与 {source} 重叠 {len(overlap)}: {overlap[:10]}")
            failures.append(f"{name} ∩ {source} = {overlap}")
    # cross-batch overlap
    v1_ids = {str(r["task_id"]) for r in load_jsonl(TRAIN_SETS["v1_12"])}
    rsi_ids = {str(r["task_id"]) for r in load_jsonl(TRAIN_SETS["rsi_20"])}
    print(f"  [{'PASS' if not (v1_ids & rsi_ids) else 'FAIL'}] v1_12 ∩ rsi_20 = {sorted(v1_ids & rsi_ids)}")
    if v1_ids & rsi_ids:
        failures.append(f"v1_12 ∩ rsi_20 = {sorted(v1_ids & rsi_ids)}")

    print("\n== DPO-v1 只读权重 ==")
    if args.dpo_adapter.exists():
        actual = sha256_file(args.dpo_adapter)
        ok = actual == DPO_V1_SHA
        print(f"  [{'PASS' if ok else 'FAIL'}] {actual}")
        if not ok:
            failures.append("DPO-v1 adapter SHA-256 mismatch")
    else:
        print(f"  [MISSING] {args.dpo_adapter}")
        failures.append("DPO-v1 adapter missing")

    union = sorted(set().union(*redlines.values()))
    manifest = {
        "schema_version": "verp-frozen-ids-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_unique_frozen_ids": len(union),
        "union_sha256": hashlib.sha256("\n".join(union).encode()).hexdigest(),
        "splits": {k: sorted(v) for k, v in redlines.items()},
        "provenance": provenance,
        "flip_key_to_task_id": flip_map,
        "missing_sources": missing_sources,
        "all_frozen_ids": union,
    }
    if failures:
        print(f"\n[RESULT] BLOCKED：{len(failures)} 项红线违例")
        for f in failures:
            print(f"  - {f}")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {args.out} | 去重红线 {len(union)} 个 | union_sha256 {manifest['union_sha256'][:12]}…")
    print("\n[RESULT] PASS：训练集与全部已知红线零重叠")
    if missing_sources:
        print(f"[NOTE] 仍有 {len(missing_sources)} 个红线源缺失，门禁 2 不能全量开跑：")
        for m in missing_sources:
            print(f"  - {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
