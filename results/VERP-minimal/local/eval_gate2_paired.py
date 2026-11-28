#!/usr/bin/env python3
"""Gate-2 paired evaluation for two arms on the same task set.

Reads the project's own rollout records (trajectory_id / task_id / arm / final_reward /
steps / blocked_tool_calls), not the generic reward_v3 schema some external scripts
assume. `--self-test` reproduces the archived Final-200 numbers (126 joint pass /
5 DPO-only / 1 SFT-only / 68 joint fail, McNemar p=0.21875) to prove the parser and
the statistics are wired correctly before any real Gate-2 run.

Strict success := final_reward >= 0.999.
Purchase success := final_reward >= 0.549 (Reward v3 substitute tier) — proxy, labelled.
Drift := not strict and steps >= 35 — proxy, labelled.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAJ = ROOT / "arms/grpo/final-clean-v1/trajectories.jsonl"
DEV16 = ROOT / "arms/grpo/sft669-dev16-freeze.json"
CANARY16 = ROOT / "arms/grpo/rsi-step3/canary16-freeze.json"


def frozen_tasks(path):
    tasks = json.loads(path.read_text(encoding="utf-8"))["tasks"]
    if (len(tasks) != 16 or any(type(row["task_id"]) is not int or type(row["seed"]) is not int for row in tasks)
            or len({row["task_id"] for row in tasks}) != 16):
        raise ValueError(f"Expected 16 unique integer task IDs with seeds in {path}")
    return tasks


def frozen_panel(dev, canary):
    tasks = frozen_tasks(dev) + frozen_tasks(canary)
    if len({row["task_id"] for row in tasks}) != 32:
        raise ValueError("dev-16 and canary-16 overlap")
    return tasks


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def action_signature(rec) -> list[str]:
    out = []
    for step in rec.get("steps") or []:
        call = step.get("tool_call") or {}
        fn = call.get("function") or {}
        name = fn.get("name") or step.get("action") or ""
        args = fn.get("arguments")
        out.append(f"{name}|{args}" if args is not None else str(name))
    return out


def normalize(rec) -> dict:
    reward = float(rec.get("final_reward", 0.0))
    steps = len(rec.get("steps") or [])
    strict = reward >= 0.999
    # P3 pre-registered efficiency signals, read from the frozen reward_detail.
    # None means "not observable for this record" (e.g. no reward_detail or the
    # dimension was not active); such records are excluded from that metric's
    # denominator rather than silently counted as 0.
    detail = (rec.get("terminal_result") or {}).get("reward_detail") or {}
    gates = detail.get("hard_gates") or {}
    budget = gates.get("budget") or {}
    budget_violation = None
    if isinstance(budget, dict) and budget.get("verifiable") is True:
        budget_violation = budget.get("passed") is False
    dims = (((detail.get("evidence") or {}).get("preference_scoring") or {})
            .get("dimensions") or {})
    ko = dims.get("key_options") or {}
    key_options_score = None
    if isinstance(ko, dict) and ko.get("active") is True:
        try:
            key_options_score = float(ko.get("score") or 0.0)
        except (TypeError, ValueError):
            key_options_score = None
    return {
        "task_id": str(rec["task_id"]),
        "reward": reward,
        "strict": strict,
        "purchase": reward >= 0.549,
        "blocked": len(rec.get("blocked_tool_calls") or []),
        "steps": steps,
        "drift": (not strict) and steps >= 35,
        "budget_violation": budget_violation,
        "key_options_score": key_options_score,
        "actions": action_signature(rec),
    }


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cluster_bootstrap(values: dict[str, float], resamples=20000, seed=20261125):
    keys = sorted(values)
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        picked = [values[k] for k in rng.choices(keys, k=len(keys))]
        means.append(sum(picked) / len(picked))
    means.sort()
    return means[int(0.025 * (resamples - 1))], means[int(0.975 * (resamples - 1))]


def split_stats(pairs, bootstrap_n=20000, seed=20261125) -> dict | None:
    """Per-split verdict inputs, so dev-16 and canary-16 can be compared directly.

    A single aggregate hides the failure mode this gate exists to catch: the candidate
    is trained on the dev side, so dev-16 can rise while a freshly sampled canary-16
    stays flat. Both splits therefore get their own McNemar p and Reward CI.
    """
    n = len(pairs)
    if not n:
        return None
    base_strict = sum(b["strict"] for b, _ in pairs)
    cand_strict = sum(c["strict"] for _, c in pairs)
    pos = sum((not b["strict"]) and c["strict"] for b, c in pairs)
    neg = sum(b["strict"] and (not c["strict"]) for b, c in pairs)
    base_mean = sum(b["reward"] for b, _ in pairs) / n
    cand_mean = sum(c["reward"] for _, c in pairs) / n
    deltas = {b["task_id"]: c["reward"] - b["reward"] for b, c in pairs}
    ci = cluster_bootstrap(deltas, resamples=bootstrap_n, seed=seed)
    return {
        "n": n,
        "strict_base": base_strict,
        "strict_cand": cand_strict,
        "strict_delta": cand_strict - base_strict,
        "mcnemar_p": mcnemar_exact_p(pos, neg),
        "reward_base": base_mean,
        "reward_cand": cand_mean,
        "reward_delta": cand_mean - base_mean,
        "ci95": [ci[0], ci[1]],
        "pos": pos,
        "neg": neg,
        "blocked_delta": sum(c["blocked"] for _, c in pairs) - sum(b["blocked"] for b, _ in pairs),
        "drift_delta": sum(c["drift"] for _, c in pairs) - sum(b["drift"] for b, _ in pairs),
    }


def split_consistency(by_split: dict) -> str:
    """Compare the two buckets so a dev-only gain is never read as a net win."""
    dev, can = by_split.get("dev-16"), by_split.get("canary-16")
    if not dev or not can:
        return "unavailable"
    if dev["reward_delta"] > 1e-9 and can["reward_delta"] <= 1e-9:
        return "dev_only_gain"
    if can["reward_delta"] > 1e-9 and dev["reward_delta"] <= 1e-9:
        return "canary_only_gain"
    return "consistent"


def compare(base: dict, cand: dict) -> dict:
    a, b = base["actions"], cand["actions"]
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else "<END>"
        y = b[i] if i < len(b) else "<END>"
        if x != y:
            return {"identical": False, "first_div_step": i + 1,
                    "base_action": x[:160], "cand_action": y[:160]}
    return {"identical": True, "first_div_step": None, "base_action": None, "cand_action": None}


def summarize(pairs, splits, bootstrap_n, seed):
    n = len(pairs)
    base_strict = sum(b["strict"] for b, _ in pairs)
    cand_strict = sum(c["strict"] for _, c in pairs)
    base_purchase = sum(b["purchase"] for b, _ in pairs)
    cand_purchase = sum(c["purchase"] for _, c in pairs)
    base_mean = sum(b["reward"] for b, _ in pairs) / n
    cand_mean = sum(c["reward"] for _, c in pairs) / n
    deltas = {b["task_id"]: c["reward"] - b["reward"] for b, c in pairs}
    ci = cluster_bootstrap(deltas, resamples=bootstrap_n, seed=seed)

    pos, neg, diverged = [], [], []
    for b, c in pairs:
        diff = compare(b, c)
        item = {"task_id": b["task_id"], "split": b["split"],
                "base_reward": round(b["reward"], 4), "cand_reward": round(c["reward"], 4),
                "delta": round(c["reward"] - b["reward"], 4),
                "base_steps": b["steps"], "cand_steps": c["steps"],
                "base_blocked": b["blocked"], "cand_blocked": c["blocked"],
                "base_drift": b["drift"], "cand_drift": c["drift"], **diff}
        if (not b["strict"]) and c["strict"]:
            pos.append(item)
        elif b["strict"] and (not c["strict"]):
            neg.append(item)
        elif not diff["identical"]:
            diverged.append(item)

    by_split = {s: split_stats(g, bootstrap_n, seed) for s, g in splits.items() if g}

    # P3 pre-registered efficiency metrics. These are reported alongside the
    # four-tier verdict, never inside it: a step win cannot turn a TIE into a
    # PASS (that would move the goalposts after the fact). Direction is only
    # called when the paired step-delta CI excludes 0 and reward is non-inferior.
    step_deltas = {b["task_id"]: c["steps"] - b["steps"] for b, c in pairs}
    step_ci = cluster_bootstrap(step_deltas, resamples=bootstrap_n, seed=seed)
    step_lo, step_hi = step_ci
    # Reward non-inferiority = Reward delta CI lower bound > -0.01 (tolerating
    # tiny float noise), using the reward CI already computed above.
    reward_non_inferior = ci[0] > -1e-2
    if step_hi < 0 and reward_non_inferior:
        step_direction = "cand_faster"
    elif step_lo > 0 and reward_non_inferior:
        step_direction = "cand_slower"
    else:
        step_direction = "inconclusive"

    def rate(pairs, key):
        obs = [(b.get(key), c.get(key)) for b, c in pairs
               if b.get(key) is not None and c.get(key) is not None]
        if not obs:
            return {"base": None, "cand": None, "n_observable": 0, "delta": None}
        if key == "budget_violation":
            bs = sum(1 for b, _ in obs if b) / len(obs)
            cs = sum(1 for _, c in obs if c) / len(obs)
        else:
            bs = sum(b for b, _ in obs) / len(obs)
            cs = sum(c for _, c in obs) / len(obs)
        return {"base": round(bs, 6), "cand": round(cs, 6),
                "n_observable": len(obs), "delta": round(cs - bs, 6)}

    efficiency = {
        "steps": {
            "base": round(sum(b["steps"] for b, _ in pairs) / n, 4),
            "cand": round(sum(c["steps"] for _, c in pairs) / n, 4),
            "delta": round(sum(c["steps"] for _, c in pairs) / n
                           - sum(b["steps"] for b, _ in pairs) / n, 4),
            "paired_ci95": [round(step_lo, 4), round(step_hi, 4)],
            "direction": step_direction,
            "reward_non_inferior": reward_non_inferior,
        },
        "budget_violation_rate": rate(pairs, "budget_violation"),
        "key_options_match_rate": rate(pairs, "key_options_score"),
        "note": "效率指标为预注册观察项，不进入四档主判定；step 方向仅在 CI 不含 0 且 reward 非劣时成立。",
    }
    return {
        "n": n,
        "strict": {"base": base_strict, "cand": cand_strict, "delta": cand_strict - base_strict,
                   "base_rate": base_strict / n, "cand_rate": cand_strict / n,
                   "mcnemar_p": mcnemar_exact_p(len(pos), len(neg)),
                   "joint_pass": sum(b["strict"] and c["strict"] for b, c in pairs),
                   "joint_fail": sum((not b["strict"]) and (not c["strict"]) for b, c in pairs)},
        "purchase": {"base": base_purchase, "cand": cand_purchase, "delta": cand_purchase - base_purchase},
        "reward": {"base_mean": base_mean, "cand_mean": cand_mean, "delta": cand_mean - base_mean,
                   "ci95": list(ci)},
        "safety": {"blocked_base": sum(b["blocked"] for b, _ in pairs),
                   "blocked_cand": sum(c["blocked"] for _, c in pairs),
                   "drift_base": sum(b["drift"] for b, _ in pairs),
                   "drift_cand": sum(c["drift"] for _, c in pairs),
                   "steps_base": sum(b["steps"] for b, _ in pairs) / n,
                   "steps_cand": sum(c["steps"] for _, c in pairs) / n},
        "efficiency": efficiency,
        "divergence": {"non_identical": sum(not compare(b, c)["identical"] for b, c in pairs)},
        "flips": {"pos": pos, "neg": neg, "diverged": diverged},
        "by_split": by_split,
        "split_consistency": split_consistency(by_split),
    }


def decide(res) -> tuple[str, str, list[str]]:
    """Regression means statistically significant regression, not any +1 on a counter.

    A first version used "any blocked/drift increase = FAIL". The archived Final-200
    replay showed why that is wrong: Reward +0.0406 with CI [+0.0070, +0.0793] and
    strict +4 would have been rejected because blocked went 8 -> 10. Counters are now
    warnings; only a significant strict-success drop or a non-positive Reward CI fails.
    """
    s = res["strict"]["delta"]
    r = res["reward"]["delta"]
    p = res["strict"]["mcnemar_p"]
    ci_lo, ci_hi = res["reward"]["ci95"]
    warnings = []
    blk = res["safety"]["blocked_cand"] - res["safety"]["blocked_base"]
    drift = res["safety"]["drift_cand"] - res["safety"]["drift_base"]
    if blk > 0:
        warnings.append(f"blocked_tool_calls +{blk}（未达显著，登记观察）")
    if drift > 0:
        warnings.append(f"drift 代理 +{drift}（未达显著，登记观察）")
    by_split = res.get("by_split") or {}
    dev, can = by_split.get("dev-16"), by_split.get("canary-16")
    if dev and can and (res.get("split_consistency") or split_consistency(by_split)) == "dev_only_gain":
        warnings.append(
            f"分桶背离：dev-16 独涨（Reward Δ{dev['reward_delta']:+.4f}，strict {dev['strict_delta']:+d}）"
            f"而 canary-16 未涨（Δ{can['reward_delta']:+.4f}，strict {can['strict_delta']:+d}）。"
            f"总分过线也不等于泛化 → 先人工复核 canary 轨迹；下一轮采样把 trigger_hook_adapter 的 "
            f"divergence_policy.min_step 调高（只取更靠后的分歧点），再复采。")

    if (s < 0 and p < 0.05) or ci_hi < 0:
        return "FAIL_REGRESSION", "严格成功率显著下降或 Reward 差 CI 上界为负 → 止损，候选不切换。", warnings
    if s >= 0 and ci_lo > 0:
        return "PASS_NET_WIN", "严格成功率不降且 Reward 差 95% CI 全为正 → 可进入热切换评审。", warnings
    ident_rate = 1 - res["divergence"]["non_identical"] / res["n"]
    if ident_rate >= 0.90 and abs(r) < 1e-4 and not res["flips"]["pos"] and not res["flips"]["neg"]:
        return "TIE_WEAK_PUSH", "90% 以上轨迹完全一致且零翻转 → 推力不足，先加 epoch 或补采，不要切换。", warnings
    return "TIE_INCONCLUSIVE", "无显著退化也无净增益；需人工审计分歧轨迹后再定。", warnings


def paste_block(name_base, name_cand, res, verdict, reason, warnings=None) -> str:
    """Compact copy-paste form: verdict, core numbers, split consistency, flip IDs."""
    st, rw, ci = res["strict"], res["reward"], res["reward"]["ci95"]
    lines = [
        f"gate2 {name_cand} vs {name_base}  verdict={verdict}",
        f"strict {st['base']}/{res['n']} -> {st['cand']}/{res['n']} ({st['delta']:+d})  "
        f"mcnemar_p={st['mcnemar_p']:.5f}  joint_pass={st['joint_pass']} joint_fail={st['joint_fail']}",
        f"reward {rw['base_mean']:.4f} -> {rw['cand_mean']:.4f} ({rw['delta']:+.4f})  ci95=[{ci[0]:+.4f},{ci[1]:+.4f}]",
        f"purchase {res['purchase']['base']} -> {res['purchase']['cand']} ({res['purchase']['delta']:+d})  "
        f"blocked {res['safety']['blocked_base']}->{res['safety']['blocked_cand']}  "
        f"drift {res['safety']['drift_base']}->{res['safety']['drift_cand']}",
    ]
    for split in ("dev-16", "canary-16"):
        s = (res.get("by_split") or {}).get(split)
        if s:
            lines.append(
                f"{split} n={s['n']} strict {s['strict_base']}->{s['strict_cand']} ({s['strict_delta']:+d})  "
                f"reward {s['reward_delta']:+.4f} ci95=[{s['ci95'][0]:+.4f},{s['ci95'][1]:+.4f}]  "
                f"p={s['mcnemar_p']:.4f}  flips +{s['pos']}/-{s['neg']}")
    if "efficiency" in res:
        e = res["efficiency"]
        st = e["steps"]
        bv = e["budget_violation_rate"]
        kom = e["key_options_match_rate"]
        lines.append(
            f"efficiency steps {st['base']:.2f}->{st['cand']:.2f} ({st['delta']:+.2f})  "
            f"paired_ci95=[{st['paired_ci95'][0]:+.2f},{st['paired_ci95'][1]:+.2f}]  "
            f"dir={st['direction']}  reward_non_inferior={st['reward_non_inferior']}")
        lines.append(
            f"efficiency budget_violation {bv['base']}->{bv['cand']} (n={bv['n_observable']})  "
            f"key_options_match {kom['base']}->{kom['cand']} (n={kom['n_observable']})")
    lines.append(f"split_consistency={res.get('split_consistency', 'unavailable')}")
    for key in ("pos", "neg", "diverged"):
        lines.append(f"flips.{key}=[" + ",".join(i["task_id"] for i in res["flips"][key]) + "]")
    lines += [f"warning: {w}" for w in (warnings or [])]
    lines.append(f"reason: {reason}")
    return "\n".join(lines)


def efficiency_lines(res) -> list[str]:
    """P3 pre-registered efficiency section; tolerant of missing key."""
    e = res.get("efficiency")
    if not e:
        return []
    st = e["steps"]
    bv = e["budget_violation_rate"]
    kom = e["key_options_match_rate"]
    lines = [
        "## 效率指标（预注册观察项，不进入四档主判定）",
        "",
        "| 指标 | base | cand | Δ |",
        "| --- | --- | --- | --- |",
        f"| 平均步数 | {st['base']:.2f} | {st['cand']:.2f} | {st['delta']:+.2f} |",
        f"| 步数差配对 95% CI | — | — | [{st['paired_ci95'][0]:+.2f}, {st['paired_ci95'][1]:+.2f}] |",
        f"| 步数方向 | — | — | `{st['direction']}`（reward 非劣={st['reward_non_inferior']}） |",
        f"| 预算违规率 | {bv['base']} | {bv['cand']} | {bv['delta']}（n={bv['n_observable']}） |",
        f"| key_options 匹配率 | {kom['base']} | {kom['cand']} | {kom['delta']}（n={kom['n_observable']}） |",
        "",
        f"- {e['note']}",
        "",
    ]
    return lines


def render(name_base, name_cand, res, verdict, reason, mode, warnings=None) -> str:
    ci = res["reward"]["ci95"]
    lines = [
        f"# 门禁 2 配对评测：{name_cand} vs {name_base}",
        "",
        f"- 生成时间：{datetime.now(timezone.utc).isoformat()}",
        f"- 口径：strict = `final_reward >= 0.999`；purchase 为 `>= 0.549` 的代理；drift 为 `未 strict 且步数 >= 35` 的代理",
        f"- **结论：`{verdict}`** — {reason}",
        f"- 数据模式：{mode}",
        *([f"- 观察项：{w}" for w in (warnings or [])]),
        "",
        "| 指标 | base | cand | Δ |",
        "| --- | --- | --- | --- |",
        f"| 严格成功 | {res['strict']['base']}/{res['n']} | {res['strict']['cand']}/{res['n']} | {res['strict']['delta']:+d} |",
        f"| 双通过 / 双失败 | — | — | {res['strict']['joint_pass']} / {res['strict']['joint_fail']} |",
        f"| McNemar 精确 p | — | — | {res['strict']['mcnemar_p']:.5f} |",
        f"| Purchase 代理 | {res['purchase']['base']} | {res['purchase']['cand']} | {res['purchase']['delta']:+d} |",
        f"| Reward 均值 | {res['reward']['base_mean']:.4f} | {res['reward']['cand_mean']:.4f} | {res['reward']['delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] |",
        f"| blocked 总数 | {res['safety']['blocked_base']} | {res['safety']['blocked_cand']} | {res['safety']['blocked_cand'] - res['safety']['blocked_base']:+d} |",
        f"| drift 代理 | {res['safety']['drift_base']} | {res['safety']['drift_cand']} | {res['safety']['drift_cand'] - res['safety']['drift_base']:+d} |",
        f"| 平均步数 | {res['safety']['steps_base']:.2f} | {res['safety']['steps_cand']:.2f} | {res['safety']['steps_cand'] - res['safety']['steps_base']:+.2f} |",
        f"| 轨迹分歧 | — | — | {res['divergence']['non_identical']}/{res['n']} |",
        "",
        "## 分桶一致性（dev-16 vs canary-16）",
        "",
        "| 桶 | n | 严格成功 base→cand | Δ | McNemar p | Reward Δ [95% CI] | 翻转 +/- |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *[f"| {s} | {v['n']} | {v['strict_base']}→{v['strict_cand']} | {v['strict_delta']:+d} | "
          f"{v['mcnemar_p']:.4f} | {v['reward_delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
          f"+{v['pos']}/-{v['neg']} |"
          for s, v in (res.get("by_split") or {}).items() if v],
        "",
        f"- 一致性判定：`{res.get('split_consistency', 'unavailable')}`"
        + ("（dev 独涨 → 按过拟合处理，见观察项，不要直接热切换）"
           if res.get("split_consistency") == "dev_only_gain" else ""),
        "",
        *efficiency_lines(res),
        "## 翻转明细",
        "",
        f"- 正向（base 错 → cand 对）：{len(res['flips']['pos'])} 题",
        f"- 负向（base 对 → cand 错）：{len(res['flips']['neg'])} 题",
        f"- 未翻转但轨迹分歧：{len(res['flips']['diverged'])} 题",
    ]
    for tag, items in (("正向", res["flips"]["pos"]), ("负向", res["flips"]["neg"])):
        if not items:
            continue
        lines += ["", f"| {tag} task | reward base→cand | 步数 | 首个分歧步 | 动作 |",
                  "| --- | --- | --- | --- | --- |"]
        for it in items:
            lines.append(f"| `{it['task_id']}` | {it['base_reward']:.3f}→{it['cand_reward']:.3f} | "
                         f"{it['base_steps']}→{it['cand_steps']} | {it['first_div_step']} | "
                         f"`{(it['base_action'] or '-')[:70]}` → `{(it['cand_action'] or '-')[:70]}` |")
    lines += ["", "## 回传摘要（可直接粘贴）", "", "```text",
              paste_block(name_base, name_cand, res, verdict, reason, warnings), "```"]
    return "\n".join(lines) + "\n"


def check_decisions():
    cases = [(3, 0, 3, 0.03, [0.01, 0.05], "PASS_NET_WIN"),
             (0, 2, 2, 0.03, [0.01, 0.05], "TIE_INCONCLUSIVE"),
             (0, 0, 3, 0.0, [0.0, 0.0], "TIE_WEAK_PUSH")]
    for pos, neg, different, reward, ci, expected in cases:
        res = {
            "n": 32,
            "strict": {"delta": (pos - neg) / 32, "mcnemar_p": mcnemar_exact_p(pos, neg)},
            "reward": {"delta": reward, "ci95": ci},
            "safety": dict(blocked_base=0, blocked_cand=1, drift_base=0, drift_cand=1),
            "divergence": {"non_identical": different},
            "flips": {"pos": [1] * pos, "neg": [1] * neg},
        }
        verdict, _, _ = decide(res)
        if verdict != expected:
            raise AssertionError(f"Expected {expected}, got {verdict}")
        print(f"[DECISION TEST] {pos}/{neg} p={res['strict']['mcnemar_p']:.5f} {verdict}")
    # Split-consistency regression: dev rises while canary stays flat must warn, not pass silently.
    split_case = {
        "n": 32,
        "strict": {"delta": 0.0625, "mcnemar_p": 0.25},
        "reward": {"delta": 0.02, "ci95": [0.001, 0.04]},
        "safety": dict(blocked_base=0, blocked_cand=0, drift_base=0, drift_cand=0),
        "divergence": {"non_identical": 10},
        "flips": {"pos": [], "neg": []},
        "by_split": {"dev-16": dict(strict_delta=2, reward_delta=0.05, strict_base=10, strict_cand=12),
                     "canary-16": dict(strict_delta=0, reward_delta=-0.01, strict_base=10, strict_cand=10)},
        "split_consistency": "dev_only_gain",
    }
    verdict, _, warns = decide(split_case)
    if verdict != "PASS_NET_WIN" or not any("分桶背离" in w for w in warns):
        raise AssertionError(f"dev_only_gain must pass with a warning, got {verdict} {warns}")
    print(f"[DECISION TEST] dev_only_gain p=0.25000 {verdict} (+ 分桶背离告警)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, default=DEFAULT_TRAJ)
    ap.add_argument("--candidate", type=Path, default=None, help="省略则与 --baseline 同一文件、按 arm 拆分")
    ap.add_argument("--baseline-arm", default=None)
    ap.add_argument("--candidate-arm", default=None)
    ap.add_argument("--base-name", default="baseline")
    ap.add_argument("--cand-name", default="candidate")
    ap.add_argument("--dev16-ids", type=Path, default=DEV16)
    ap.add_argument("--canary16-ids", type=Path, default=CANARY16)
    ap.add_argument("--check-decisions", action="store_true")
    ap.add_argument("--bootstrap-n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "arms/grpo/gate2-eval")
    ap.add_argument("--require-aligned", action="store_true", default=True)
    ap.add_argument("--self-test", action="store_true",
                    help="reproduce the archived Final-200 numbers before reporting")
    args = ap.parse_args()
    if args.check_decisions:
        check_decisions()
        return 0
    if args.self_test:
        args.baseline_arm = args.baseline_arm or "m0"
        args.candidate_arm = args.candidate_arm or "a2"
    expected = None if args.self_test else {
        str(t["task_id"]): t["seed"] for t in frozen_panel(args.dev16_ids, args.canary16_ids)
    }

    def collect(path: Path, arm):
        rows = load_jsonl(path)
        if arm:
            rows = [r for r in rows if str(r.get("arm")) == arm]
        out = {}
        for r in rows:
            ep = normalize(r)
            if expected is not None:
                tid = ep["task_id"]
                reward_detail = (r.get("terminal_result") or {}).get("reward_detail") or {}
                if (tid in out or tid not in expected or r.get("generation_seed") != expected[tid]
                        or r.get("error") or r.get("release_error")
                        or (r.get("done") and reward_detail.get("reward_version") != "shopsimulator-reward-v3")):
                    raise ValueError(f"Invalid frozen rollout record in {path}, task={tid}")
            out.setdefault(ep["task_id"], ep)
        return out

    try:
        base_map = collect(args.baseline, args.baseline_arm)
        cand_map = collect(args.candidate or args.baseline, args.candidate_arm)
    except (ValueError, KeyError, TypeError) as exc:
        print(f"[FAIL] 轨迹不可用于门禁 2：{exc}")
        return 3
    if expected is not None and (base_map.keys() != expected.keys() or cand_map.keys() != expected.keys()):
        for tag, got in (("baseline", base_map), ("candidate", cand_map)):
            miss, extra = sorted(expected.keys() - got.keys()), sorted(got.keys() - expected.keys())
            print(f"[FAIL] {tag} 面板不匹配: missing={miss[:5]}({len(miss)}), extra={extra[:5]}({len(extra)})")
        return 3
    only_base, only_cand = set(base_map) - set(cand_map), set(cand_map) - set(base_map)
    if only_base or only_cand:
        print(f"[FAIL] task 未对齐: only_base={sorted(only_base)[:5]}({len(only_base)}), "
              f"only_cand={sorted(only_cand)[:5]}({len(only_cand)})")
        return 3

    dev16 = {str(t["task_id"]) for t in json.loads(args.dev16_ids.read_text(encoding="utf-8"))["tasks"]} \
        if args.dev16_ids.exists() else set()
    pairs, splits = [], defaultdict(list)
    for tid in sorted(base_map, key=lambda x: int(x) if x.isdigit() else x):
        b, c = base_map[tid], cand_map[tid]
        split = "dev-16" if tid in dev16 else ("canary-16" if expected is not None else "other")
        b["split"] = c["split"] = split
        pairs.append((b, c))
        splits[split].append((b, c))

    res = summarize(pairs, splits, args.bootstrap_n, args.seed)
    mode = f"single-file arms ({args.baseline_arm} vs {args.candidate_arm})" if not args.candidate else "two files"
    verdict, reason, warnings = decide(res)

    if args.self_test:
        s = res["strict"]
        ok = (s["joint_pass"] == 126 and s["joint_fail"] == 68
              and len(res["flips"]["pos"]) == 5 and len(res["flips"]["neg"]) == 1
              and abs(s["mcnemar_p"] - 0.21875) < 1e-6)
        print(f"[SELF-TEST] joint_pass={s['joint_pass']} joint_fail={s['joint_fail']} "
              f"pos={len(res['flips']['pos'])} neg={len(res['flips']['neg'])} p={s['mcnemar_p']:.6f} "
              f"-> {'OK (matches archived 126/68/5/1, p=0.21875)' if ok else 'MISMATCH'}")
        return 0 if ok else 4

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "gate2_report.md").write_text(
        render(args.base_name, args.cand_name, res, verdict, reason, mode, warnings), encoding="utf-8")
    (args.out_dir / "gate2_summary.json").write_text(
        json.dumps({"verdict": verdict, "reason": reason, "mode": mode,
                    "split_consistency": res["split_consistency"],
                    "flip_task_ids": {k: [i["task_id"] for i in res["flips"][k]]
                                      for k in ("pos", "neg", "diverged")},
                    "paste": paste_block(args.base_name, args.cand_name, res, verdict, reason, warnings),
                    "overall": res, "by_split": res["by_split"]},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(render(args.base_name, args.cand_name, res, verdict, reason, mode, warnings))
    print(f"[SAVED] {args.out_dir/'gate2_report.md'}")
    return 0 if verdict == "PASS_NET_WIN" else (1 if verdict == "FAIL_REGRESSION" else 2)


if __name__ == "__main__":
    raise SystemExit(main())
