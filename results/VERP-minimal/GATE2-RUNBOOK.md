# 门禁 2 上机手册

在 Linux 服务器的 `results/VERP-minimal` 根目录执行。保留上传清单中的相对路径。服务器已有相同文件且哈希通过时可省略上传。模型运行环境须具备项目已验证的 CUDA、PyTorch、Transformers、PEFT 和 bitsandbytes，以及配套的 ShopSimulator v2.1 目录和 Python。

## 双臂启动

环境变量使用服务器上的实际绝对路径。其中 `VERP_BASE` 指到冻结的 Qwen3.5-2B 快照目录，目录名为 `15852e8c16360a2fea060d615a32b45270f8a8fc`。`VERP_SHOP` 是含 `shop_env/pack_api.py` 和 `search_engine/products.sqlite3` 的模拟器根目录。

```bash
set -euo pipefail
: "${VERP_PY:?set CUDA environment Python}"
: "${VERP_BASE:?set frozen model snapshot directory}"
: "${VERP_SHOP:?set ShopSimulator root}"
: "${VERP_SIM_PY:?set simulator Python}"
sha256sum -c GATE2-UPLOAD.SHA256SUMS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
baseline=server-out/dpo-final669-evidence/adapter
candidate=server-out/step3-anchor-ablation/step3-nll0/epoch-2/adapter
run="server-out/gate2-$(date -u +%Y%m%dT%H%M%SZ)"
common=(--base "$VERP_BASE" --shop "$VERP_SHOP" --sim-python "$VERP_SIM_PY")
"$VERP_PY" -B local/run_gate2_arm.py --arm dpo-v1 --adapter "$baseline" --out "$run/dpo-v1" --preflight
"$VERP_PY" -B local/run_gate2_arm.py --arm rsi --adapter "$candidate" --out "$run/rsi" --preflight
"$VERP_PY" -B local/run_gate2_arm.py --arm dpo-v1 --adapter "$baseline" --out "$run/dpo-v1" "${common[@]}"
"$VERP_PY" -B local/run_gate2_arm.py --arm rsi --adapter "$candidate" --out "$run/rsi" "${common[@]}"
verdict_rc=0
"$VERP_PY" -B local/eval_gate2_paired.py \
  --baseline "$run/dpo-v1/trajectories.jsonl" --candidate "$run/rsi/trajectories.jsonl" \
  --base-name DPO-v1 --cand-name eea0300f --out-dir "$run/paired" || verdict_rc=$?
test -s "$run/paired/gate2_summary.json" && test "$verdict_rc" -le 2
```

两臂各自启动 Python、加载基座与单个完整 LoRA、调用 `eval()`，并在独立模拟器进程中逐题重置。相同任务使用相同冻结种子。每臂 32 条有效记录才可汇总。汇总退出码 0 表示净胜，1 表示退化，2 表示平局或证据不足。查看 `gate2_summary.json` 中的 `verdict` 再选预案。

## 预案 A · TIE_WEAK_PUSH

在同一 Bash 会话用 DPO-v1 起点、原 20 对、纯 DPO 重训到第 3 轮。历史两轮为分钟级，本轮三轮耗时待服务器实测。

```bash
"$VERP_PY" -B local/step3_incremental_dpo.v2.py \
  --base "$VERP_BASE" --adapter "$baseline" --run "$run/probe-epoch3" \
  --pairs arms/grpo/rsi-step3/prepared/train-pairs.jsonl --pretokenized \
  --chosen-nll 0.0 --epochs 3 --seed 20261125 --compute-dtype bfloat16
```

## 预案 B · FAIL_REGRESSION

先对 32 对合并池做 SFT-669 起点的前向体检，再按原 20 对、同一起点和超参执行标签随机翻转对照。前向体检的约 1 分钟目标待上机实测。标签翻转使用 `--label-flip 0.5`，在固定种子下独立交换每对标签并反转参考 margin。单个种子产生一次 null 对照。

```bash
"$VERP_PY" -B local/audit_merged_pool.py --forward \
  --base "$VERP_BASE" --adapter arms/sft-full/server-out/draft-final-669/adapter \
  --out-json "$run/pool-sft669.json" --out-md "$run/pool-sft669.md"
"$VERP_PY" -B local/step3_incremental_dpo.v2.py \
  --base "$VERP_BASE" --adapter "$baseline" --run "$run/probe-label-null" \
  --pairs arms/grpo/rsi-step3/prepared/train-pairs.jsonl --pretokenized \
  --chosen-nll 0.0 --epochs 2 --seed 20261125 --compute-dtype bfloat16 --label-flip 0.5
```

## 上传与归档

`GATE2-UPLOAD.SHA256SUMS` 列出双臂、报告汇总与两套诊断命令所需文件的 SHA-256。另同步清单本身与本手册。基座快照、搜索索引和 CUDA 环境来自服务器现有部署。候选最小 adapter 从本地消融证据 ZIP 提取并核验。

待提交范围为本手册、`GATE2-UPLOAD.SHA256SUMS`、`STATUS.md`、`local/{check_stage1_redlines,eval_gate2_paired,run_gate2_arm}.py` 和 `arms/grpo/rsi-step3/{canary16-freeze,frozen_ids}.json`。按仓库白名单逐文件暂存。模型权重、缓存和凭据留在本地忽略范围。
