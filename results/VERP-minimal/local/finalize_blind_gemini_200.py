"""Finalize the 200-item Gemini blind judge after the low-rate resumed runs.

Deduplicates the two result trees, verifies every (agent, item) has one valid
answer, deblindes A/B through the frozen blind map, and writes the final report.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AUDIT = ROOT / "arms" / "grpo" / "final-clean-audit"
BASE = AUDIT / "blind_gemini_200"
RESULTS = [BASE / "run_20261125" / "results", BASE / "run_20261125_resume" / "results"]
PROMPTS = BASE / "prompts"
BLIND_MAP = AUDIT / "blind_map_20261124.json"
AGENTS = [f"agent_{i:02d}" for i in range(1, 11)]

sys.path.insert(0, str(HERE))
from analyze_blind_gemini_200 import instruction_from_prompt, is_complete, task_id_map  # noqa: E402


def main() -> None:
    blind = json.loads(BLIND_MAP.read_text(encoding="utf-8"))
    positions = {str(k): v for k, v in blind["positions"].items()}
    facts = task_id_map()

    item_task: dict[str, int] = {}
    for agent in AGENTS:
        prompts = json.loads((PROMPTS / f"{agent}.json").read_text(encoding="utf-8"))
        for item, prompt in enumerate(prompts, start=1):
            candidates = facts.get(instruction_from_prompt(prompt), [])
            if len(candidates) != 1:
                raise ValueError(f"{agent} item {item}: {candidates}")
            item_task[f"{agent}:{item}"] = candidates[0]
    assert len(set(item_task.values())) == 200
    assert set(map(str, item_task.values())) == set(positions)

    unique: dict[str, dict] = {}
    duplicates: list[dict] = []
    rejected: list[dict] = []
    for agent in AGENTS:
        for source in RESULTS:
            path = source / f"{agent}.jsonl"
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                ok, why = is_complete(row)
                key = f"{agent}:{row.get('item')}"
                if not ok:
                    if row.get("error") != "rate_limited":
                        rejected.append({"agent": agent, "item": row.get("item"), "why": why})
                    continue
                if key in unique:
                    previous = unique[key]
                    if previous["preference"] != row["preference"]:
                        raise ValueError(f"conflicting duplicate answer for {key}")
                    duplicates.append(
                        {
                            "agent": agent,
                            "item": row["item"],
                            "preference": row["preference"],
                            "timestamps": [previous["timestamp"], row["timestamp"]],
                        }
                    )
                    continue
                unique[key] = row

    missing = [f"{agent}:{i}" for agent in AGENTS for i in range(1, 21) if f"{agent}:{i}" not in unique]
    if missing:
        raise ValueError(f"missing items: {missing}")

    anonymous = Counter(row["preference"] for row in unique.values())
    deblinded = Counter()
    deblinded_detail = []
    for key, row in unique.items():
        task_id = item_task[key]
        position = positions[str(task_id)]
        pref = row["preference"]
        arm = "tie" if pref == "TIE" else position[pref]
        deblinded[arm] += 1
        deblinded_detail.append(
            {
                "agent": row["agent"],
                "item": row["item"],
                "task_id": task_id,
                "preference": pref,
                "arm": arm,
                "reason": row["reason"],
            }
        )

    total_non_tie = deblinded["SFT"] + deblinded["DPO"]
    sft_rate = deblinded["SFT"] / total_non_tie if total_non_tie else 0.0
    report = {
        "status": "complete",
        "expected": 200,
        "unique_valid": len(unique),
        "anonymous_preference": dict(anonymous),
        "deblinded_arm_counts": dict(deblinded),
        "non_tie_total": total_non_tie,
        "sft_share_of_non_tie": sft_rate,
        "duplicates": duplicates,
        "rejected_rows": rejected,
        "seed": blind["seed"],
        "result_sources": [str(path.relative_to(ROOT)) for path in RESULTS],
        "detail": deblinded_detail,
    }
    out = BASE / "final_blind_result.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Gemini 盲评 200 题最终结果",
        "",
        f"- 有效唯一答卷：**{len(unique)}/200**，无缺失。",
        f"- 匿名偏好：A {anonymous['A']}，B {anonymous['B']}，tie {anonymous['TIE']}。",
        f"- 解盲：SFT {deblinded['SFT']}，DPO {deblinded['DPO']}，tie {deblinded['tie']}。",
        f"- 非平局中 DPO {deblinded['DPO']} / {total_non_tie}（{deblinded['DPO']/total_non_tie:.1%}），"
        f"SFT {deblinded['SFT']} / {total_non_tie}（{sft_rate:.1%}）。",
        f"- 重复行 {len(duplicates)} 条，均为同题同偏好，已去重；拒绝行 {len(rejected)} 条。",
        "- 结果文件：`run_20261125/results/` + `run_20261125_resume/results/`，"
        "旧试运行目录 `blind_gemini_200/results/` 未纳入。",
        "",
    ]
    md = BASE / "final_blind_result.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    print(f"unique={len(unique)} anonymous={dict(anonymous)} deblinded={dict(deblinded)}")
    print(f"duplicates={len(duplicates)} rejected={len(rejected)}")
    print(f"wrote {out.relative_to(ROOT)} and {md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
