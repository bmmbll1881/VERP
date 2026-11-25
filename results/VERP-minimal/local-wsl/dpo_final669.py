"""DPO from the frozen SFT-669 adapter on the audited SFT-669 preference pairs.

Runs on Kaggle T4 (local machine has no torch/transformers). Self-contained:
consumes the already-built pairs (input_ids/labels) directly, so no re-encoding
and no merged model are needed. Adds the chosen-logp health check that was
missing in the Stage B v1 run whose chosen absolute logp collapsed.

argv: <pairs-dir> <base-model> <adapter-dir> <out-dir> <deadline-epoch>
"""
import json
import math
import random
import sys
import time
from hashlib import sha256
from pathlib import Path
from statistics import mean

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForMultimodalLM, BitsAndBytesConfig

SIDES = ("chosen", "rejected")
BETA = 0.1
LR = 5e-6
SEED = 20261124
MAX_EPOCHS = 2
STOP_CHOSEN_LOGP = -0.15   # hard stop if chosen mean logp drops this far
STOP_TRAIN_LOSS = 0.2
DEADLINE_RESERVE = 150


def digest(path):
    h = sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_pairs(pairs_dir):
    report = json.loads((pairs_dir / "pair-report.json").read_text(encoding="utf-8"))
    splits = {}
    for split in ("train", "dev"):
        path = pairs_dir / f"{split}-pairs.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        actual = digest(path)
        expected = report["splits"][split]["pairs_sha256"]
        if actual != expected:
            raise SystemExit(f"{split} pair hash mismatch: {actual} != {expected}")
        compact = []
        for row in rows:
            item = {"task_id": row["task_id"], "source_ids": row.get("source_ids", [])}
            for side in SIDES:
                ex = row[side]
                item[side] = {"input_ids": ex["input_ids"], "labels": ex["labels"]}
            compact.append(item)
        splits[split] = compact
    if report.get("require_replay") is not True:
        raise SystemExit("pairs are not replay-verified")
    gate = report["gate"]
    ntrain = len(splits["train"])
    ntasks = len({p["task_id"] for p in splits["train"]})
    ndev = len(splits["dev"])
    print(f"PAIRS train={ntrain}/{ntasks}tasks dev={ndev} gate={gate}", flush=True)
    if (ntrain < gate["min_train_pairs"] or ntasks < gate["min_train_tasks"]
            or ndev < gate["min_dev_pairs"]):
        raise SystemExit("pair gate failed")
    return splits, report


def build_model(base_model, adapter_dir):
    base = AutoModelForMultimodalLM.from_pretrained(
        base_model, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa",
        device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True})
    base.config.use_cache = False
    # FP32 NF4 compute: the earlier FP16 DPO produced non-finite LoRA gradients.
    from bitsandbytes.nn import Linear4bit
    for layer in base.modules():
        if isinstance(layer, Linear4bit):
            layer.compute_dtype = torch.float32
            layer.compute_type_is_set = True
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True,
                                      local_files_only=True)
    for config in model.peft_config.values():
        config.lora_dropout = 0.0
    for layer in model.modules():
        for dropout in getattr(layer, "lora_dropout", {}).values():
            if isinstance(dropout, torch.nn.Dropout):
                dropout.p = 0.0
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not trainable or any(".lora_" not in n for n in trainable):
        raise SystemExit("trainable parameters are not policy LoRA only")
    return model, trainable


def logp(model, example):
    ids = torch.tensor([example["input_ids"]], device="cuda")
    labels = torch.tensor(example["labels"][1:], device="cuda")
    positions = torch.where(labels != -100)[0]
    if positions.numel() == 0 or not torch.equal(ids[0, positions + 1], labels[positions]):
        raise SystemExit("label/ids alignment broken")
    logits = model(input_ids=ids, logits_to_keep=positions).logits[0].float()
    return -torch.nn.functional.cross_entropy(logits, labels[positions])


def evaluate(model, pairs, tag):
    model.eval()
    cache = {}
    rows = []
    with torch.no_grad():
        for i, pair in enumerate(pairs, 1):
            row = {}
            for side in SIDES:
                ex = pair[side]
                key = (tuple(ex["input_ids"]), tuple(ex["labels"]))
                if key not in cache:
                    cache[key] = logp(model, ex).item()
                row[side] = cache[key]
            row["margin"] = row["chosen"] - row["rejected"]
            rows.append(row)
            if i % 10 == 0 or i == len(pairs):
                print(f"EVAL {tag} {i}/{len(pairs)}", flush=True)
    return rows


def mean_delta(before, after, field):
    """Mean paired change of one logp field, using the frozen summary arithmetic."""
    return mean(b[field] - a[field] for a, b in zip(before, after))


def summarize(before, after):
    return {
        "mean_margin": mean(r["margin"] for r in after),
        "margin_delta": mean_delta(before, after, "margin"),
        "wins": sum(r["margin"] > 0 for r in after),
        "initial_wins": sum(r["margin"] > 0 for r in before),
        "win_flips": sum(a["margin"] <= 0 < b["margin"] for a, b in zip(before, after)),
        "chosen_logp_delta": mean_delta(before, after, "chosen"),
        "rejected_logp_delta": mean_delta(before, after, "rejected"),
    }


def main():
    pairs_dir, base_model, adapter_dir, out_dir = (Path(x).resolve(strict=True)
                                                     for x in sys.argv[1:5])
    deadline = float(sys.argv[5])
    if deadline - time.time() < DEADLINE_RESERVE:
        raise SystemExit("DPO time gate")
    out_dir.mkdir(parents=True, exist_ok=True)
    splits, report = load_pairs(pairs_dir)
    weights_sha = digest(adapter_dir / "adapter_model.safetensors")
    config_sha = digest(adapter_dir / "adapter_config.json")
    print(f"ADAPTER weights={weights_sha} config={config_sha}", flush=True)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model, trainable = build_model(base_model, adapter_dir)
    print("MODEL_LOADED", flush=True)

    before_train = evaluate(model, splits["train"], "reference-train")
    before_dev = evaluate(model, splits["dev"], "m0-dev")
    reference = [r["margin"] for r in before_train]
    if any(not math.isfinite(v) for v in reference):
        raise SystemExit("nonfinite reference margin")

    opt = torch.optim.AdamW(trainable.values(), lr=LR, foreach=False)
    history = []
    down = 0
    prior_dev = mean(r["margin"] for r in before_dev)
    stop = "max_epochs"
    for epoch in range(1, MAX_EPOCHS + 1):
        if time.time() >= deadline - DEADLINE_RESERVE:
            stop = "timebox"
            break
        model.train()
        order = list(range(len(splits["train"])))
        rng.shuffle(order)
        losses = []
        for i in order:
            if time.time() >= deadline - DEADLINE_RESERVE:
                break
            pair = splits["train"][i]
            opt.zero_grad(set_to_none=True)
            lc = logp(model, pair["chosen"])
            lrj = logp(model, pair["rejected"])
            dpo_tensor = -torch.nn.functional.logsigmoid(BETA * (lc - lrj - reference[i]))
            dpo = dpo_tensor.item()
            if not math.isfinite(dpo):
                raise SystemExit("nonfinite DPO loss")
            dpo_tensor.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            if norm.item() == 0:
                raise SystemExit("zero LoRA gradient")
            opt.step()
            losses.append(dpo)
            print(f"STEP epoch={epoch} n={len(losses)} loss={dpo:.6f} grad={norm.item():.4f}", flush=True)
        if len(losses) != len(order):
            stop = "timebox_partial_epoch"
            break
        after_dev = evaluate(model, splits["dev"], f"dev-epoch-{epoch}")
        stats = summarize(before_dev, after_dev)
        record = {"epoch": epoch, "steps": len(losses), "train_loss": mean(losses), **stats}
        history.append(record)
        print("EPOCH " + json.dumps(record, ensure_ascii=False), flush=True)
        out = out_dir / f"epoch-{epoch}"
        out.mkdir(exist_ok=True)
        model.save_pretrained(out, safe_serialization=True)
        if record["chosen_logp_delta"] < STOP_CHOSEN_LOGP:
            stop = "chosen_logp_collapse_guard"
            break
        if mean(losses) < STOP_TRAIN_LOSS:
            stop = "train_loss_below_0.2"
            break
        dev_mean = record["mean_margin"]
        down = down + 1 if dev_mean < prior_dev else 0
        prior_dev = dev_mean
        if down >= 2:
            stop = "two_consecutive_dev_decreases"
            break
    if not history:
        raise SystemExit("timebox before a complete epoch")
    latest = history[-1]
    summary = {
        "method": "SFT-669 step-level DPO", "source": "verified concurrent pairs",
        "seed": SEED, "beta": BETA, "lr": LR, "max_epochs": MAX_EPOCHS,
        "stop_reason": stop, "base_model": str(base_model),
        "base_adapter": str(adapter_dir), "base_weights_sha256": weights_sha,
        "base_config_sha256": config_sha, "pair_sha256": {
            s: digest(pairs_dir / f"{s}-pairs.jsonl") for s in ("train", "dev")},
        "train_pairs": len(splits["train"]), "dev_pairs": len(splits["dev"]),
        "plan_sha256": report["collector"]["plan_sha256"],
        "history": history, "final": latest,
        "accepted": (latest["margin_delta"] >= 0.01 and latest["win_flips"] >= 1
                     and latest["chosen_logp_delta"] >= -0.1
                     and latest["train_loss"] < math.log(2)),
        "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    if summary["accepted"]:
        best = out_dir / f"epoch-{len(history)}"
        (out_dir / "selection.json").write_text(json.dumps({
            "adapter_dir": best.name,
            "weights_sha256": digest(best / "adapter_model.safetensors"),
        }, indent=2) + "\n", encoding="utf-8")
    print("FINAL " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
