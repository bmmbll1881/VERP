# VERP｜演示与复现

[项目首页](../README.md) · [技术说明](POSTTRAINING.md) · [CPU 检查](#cpu-检查) · [复现命令](#在-wsl-复现)

## 快速预览

- **离线偏好门禁**。11 道 dev 偏好对的 mean margin 从 0.1642 升到 0.2331，wins 9 → 10，chosen 绝对 logp 仅变化 −0.0037。
- **在线六题配对**。m0 与 DPO 臂共享同一基座与模拟器，严格成功保持 4/6，平均最终奖励 0.5274 → 0.6392。
- **增益来源可定位**。六题中只有任务 14141 改变终局：从 `repeat_loop` 变为部分成功，步数 18 → 8，5 次 guard 拒绝降到 0。
- **Final-200 Clean 全量配对**。Reward v3 均值 0.4796 → 0.5202，Δ = +0.0406（95% CI [+0.0070, +0.0797]）；严格成功 127 → 131，McNemar p=0.219。
- **盲测与去偏**。200 题中 156 判平；44 道非平局正反序交换一致 37/44（84.1%），一致题中 DPO 25 vs SFT 12（p=0.0470）；DPO-v1 据此过审并锁定为最终交付基线。

[在线评测输出](../results/VERP-minimal/arms/grpo/dpo-final669-online/result.json) · [训练摘要](../results/VERP-minimal/server-out/dpo-final669-evidence/train_summary.json) · [Final-200 汇总](../results/VERP-minimal/arms/grpo/final-clean-v1/summary.json) · [盲测结果](../results/VERP-minimal/arms/grpo/final-clean-audit/blind_gemini_200/final_blind_result.md) · [交换复跑判定](../results/VERP-minimal/arms/grpo/final-clean-audit/blind_gemini_200/run_20261125_swap/swap_consistency_report.md)

## 现场顺序

1. 打开 [偏好对报告](../results/VERP-minimal/server-assets/dpo-final669-inputs/pairs/pair-report.json)，指出 `gate` 为 8 train 对 / 3 train 任务 / 2 dev 对，`require_replay=true`：每对都在真实模拟器上重放过终局，不是只看文本相似度。再给出 12 / 11 的实际对数与两个 split 的 SHA-256。
2. 打开 [在线评测](../results/VERP-minimal/arms/grpo/dpo-final669-online/result.json)，按题号说明两臂逐题对比：8107 / 4128 / 19430 / 10077 两臂都拿满 1.0，9316 两臂都是 −0.1854，只有 14141 从 −0.65 变为 0.0208。平均最终奖励的差值全部来自这一题。
3. 说明三条门禁为什么同时看：`dev_margin_up` 保证偏好方向没有走反，`chosen_logp_not_collapsed` 排除「margin 靠压低 chosen 绝对概率」的伪提升，`online_no_regression` 防止离线指标好看但真实任务退化。三项全过才允许把 DPO 臂作为候选。
4. 再打开 [Final-200 汇总](../results/VERP-minimal/arms/grpo/final-clean-v1/summary.json) 与 [交换复跑判定](../results/VERP-minimal/arms/grpo/final-clean-audit/blind_gemini_200/run_20261125_swap/swap_consistency_report.md)：奖励均值提升与盲测一致子集同向，但严格成功差异未达显著；7 道非平局翻转题按盲测不确定样本冻结，不强行裁决。

## CPU 检查

从仓库根目录运行。两项检查都只需要 Python 3.10 或以上的标准库。

```bash
python -B results/VERP-minimal/local/eval_gate2_paired.py --check-decisions
python -B results/VERP-minimal/local/eval_gate2_paired.py --self-test
```

第一项检查四个判定场景，包含 dev 独涨的分桶警告。第二项使用本地冻结轨迹复算 200 题配对结果，预期双通过 126、双失败 68、正向 5、负向 1，McNemar p=0.21875。轨迹路径为 `results/VERP-minimal/arms/grpo/final-clean-v1/trajectories.jsonl`，可用 `--baseline` 指定同口径副本。归档位置见[交接](../results/VERP-minimal/STATUS.md)。

## 在 WSL 复现

以下命令从已配置的本地项目根目录运行。该环境包含 CUDA、Qwen3.5-2B 冻结快照、SFT-669 和 DPO-v1 适配器、ShopSimulator v2.1 及其独立 Python 环境。新克隆可直接阅读已发布的结果文件。复跑另需本地模型资产、上游源码与任务集、NF4 加载脚本及六题抽样所用的任务池。

```bash
export PYTHONPATH="$PWD/results/VERP-minimal/upstream/src"
v1_adapter=results/VERP-minimal/server-out/dpo-final669-evidence/adapter
~/verp-env/bin/python results/VERP-minimal/local/eval_dpo_final669.py --preflight --dpo-adapter "$v1_adapter"
~/verp-env/bin/python results/VERP-minimal/local/eval_dpo_final669.py --out OUT --dpo-adapter "$v1_adapter"
```

路径可用 `--base`、`--sft-adapter`、`--dpo-adapter`、`--shop`、`--sim-python` 覆盖。

DPO 训练在服务器（Tesla T4 双卡）上按 `results/VERP-minimal/local/dpo_final669.py` 的参数口径执行，入参依次为 `<pairs-dir> <base-model> <adapter-dir> <out-dir> <deadline-epoch>`；本地显存不足以完成同口径反向传播，本地只做评测。

## 面试讲解

VERP 的重点不是再刷一个分数，而是把偏好学习做成可审计的数据链：先只监督动作 token 让模型学会合法工具调用，再按首个工具分歧截断、保留共享前缀、重放终局来造对，最后用离线、在线、Final-200 全量与盲测交换复跑四层证据判定是否真的变好。结论限定为「轨迹效率与边界决策上的温和、稳定改进」，不等同于严格成功率的显著跃升。
