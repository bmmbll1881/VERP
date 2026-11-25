# VERP｜演示与复现

[项目首页](../README.md) · [技术说明](POSTTRAINING.md) · [复现命令](#在-powershell-复现)

## 快速预览

- **离线偏好门禁**。11 道 dev 偏好对的 mean margin 从 0.1642 升到 0.2331，wins 9 → 10，chosen 绝对 logp 仅变化 −0.0037。
- **在线六题配对**。m0 与 DPO 臂共享同一基座与模拟器，严格成功保持 4/6，平均最终奖励 0.5274 → 0.6392。
- **增益来源可定位**。六题中只有任务 14141 改变终局：从 `repeat_loop` 变为部分成功，步数 18 → 8，5 次 guard 拒绝降到 0。

[在线评测输出](../results/VERP-minimal/arms/grpo/dpo-final669-online/result.json) · [训练摘要](../results/VERP-minimal/kaggle-out/dpo-final669-evidence/train_summary.json)

## 现场顺序

1. 打开 [偏好对报告](../results/VERP-minimal/kaggle-assets/dpo-final669-inputs/pairs/pair-report.json)，指出 `gate` 为 8 train 对 / 3 train 任务 / 2 dev 对，`require_replay=true`：每对都在真实模拟器上重放过终局，不是只看文本相似度。再给出 12 / 11 的实际对数与两个 split 的 SHA-256。
2. 打开 [在线评测](../results/VERP-minimal/arms/grpo/dpo-final669-online/result.json)，按题号说明两臂逐题对比：8107 / 4128 / 19430 / 10077 两臂都拿满 1.0，9316 两臂都是 −0.1854，只有 14141 从 −0.65 变为 0.0208。平均最终奖励的差值全部来自这一题。
3. 说明三条门禁为什么同时看：`dev_margin_up` 保证偏好方向没有走反，`chosen_logp_not_collapsed` 排除「margin 靠压低 chosen 绝对概率」的伪提升，`online_no_regression` 防止离线指标好看但真实任务退化。三项全过才允许把 DPO 臂作为候选。

## 在 PowerShell 复现

评测需要 WSL、CUDA GPU、已缓存的 Qwen3.5-2B 快照、SFT-669 适配器、DPO 适配器，以及带独立 Python 环境的 ShopSimulator v2.1 检出。路径可用 `--base`、`--sft-adapter`、`--dpo-adapter`、`--shop`、`--sim-python` 覆盖。

```powershell
# 只校验路径、显存、任务清单与模拟器可用性
python results/VERP-minimal/local-wsl/eval_dpo_final669.py --preflight
# 六题两臂配对评测，输出 trajectory 与汇总
python results/VERP-minimal/local-wsl/eval_dpo_final669.py --out OUT --dpo-adapter DIR
```

DPO 训练在 Kaggle T4×2 上按 `results/VERP-minimal/local-wsl/dpo_final669.py` 的参数口径执行，入参依次为 `<pairs-dir> <base-model> <adapter-dir> <out-dir> <deadline-epoch>`；本机 3060 Laptop 的显存不足以完成同口径反向传播，本地只做评测。

## 面试讲解

VERP 的重点不是再刷一个分数，而是把偏好学习做成可审计的数据链：先只监督动作 token 让模型学会合法工具调用，再按首个工具分歧截断、保留共享前缀、重放终局来造对，最后用离线与在线两套门禁判定是否真的变好。六题面板的增益只来自一道题的终局修复，所以结论限定为「无退化 + 单点修复」，不外推为整体能力提升。
