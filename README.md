# VERP｜长程购物 Agent 的后训练（SFT → DPO）

基于 [`YYHDBL/shopping-grpo-longhorizon`](https://github.com/YYHDBL/shopping-grpo-longhorizon)
的 ShopSimulator v2.1 环境与 Reward v3 契约，复现并改造其训练链路，完成
**监督微调（SFT）→ 偏好对齐（DPO）→ 配对在线验收**的闭环。

本仓库是面试呈现用的精简版：只保留可复核的代码、配置与结果摘要；
约 9.6 GB 的训练产物、模型权重与上传包不入库（见 `.gitignore`）。

## 我做了什么

- **SFT**：在教师轨迹上做 action-token-only LoRA 微调，只监督助手动作 token、
  mask 用户指令与环境观测；从 full-SFT 训练中按验证指标冻结 step 669 适配器
  （权重 SHA-256 `965b3095…`）作为后续对齐基座。
- **DPO**：把偏好学习做成可审计的数据链——按首个工具分歧截断、保留共享前缀、
  重放验证终局，得到 12 train / 11 dev 对（11 train 任务 / 8 dev 任务），
  通过原 8/3/2 准入线；用 FP32 NF4 compute 规避 FP16 LoRA 非有限梯度，
  冻结 `beta=0.1 / lr=5e-6 / seed=20261124`，设 chosen-logp 硬停与 dev 回退早停。
- **验收**：离线偏好门禁 + 六题配对在线门禁同时通过；补齐产物哈希、训练回执、
  模型与运行时指纹，形成可追溯证据链。

## 关键结果

| 层次 | 指标 | 结果 |
|---|---|---|
| 离线偏好（11 dev 对） | mean margin | 0.1642 → 0.2331（+0.0689），wins 9 → 10 |
| 离线偏好 | chosen logp Δ | −0.0037（未坍塌，阈值 −0.1） |
| 在线六题（m0 vs a2） | 严格成功 | 4/6 vs 4/6（无退化） |
| 在线六题 | 平均最终奖励 | 0.5274 → 0.6392 |
| 在线六题 | 平均步数 / guard 拒绝 | 10.17 → 7.83 / 5 → 0 |
| 门禁 | `online_no_regression` / `dev_margin_up` / `chosen_logp_not_collapsed` | 全部通过 |

奖励增益来自任务 14141 由 `repeat_loop` 转为部分成功，其余五题终局不变。

## 目录导览

- `docs/POSTTRAINING.md` — 面试向技术说明：SFT/DPO 的设计取舍、失败模式与证据。
- `s1_token_level_base.py` — 独立教学脚本：token mask、PPO clip 与 DPO pair loss。
- `results/VERP-minimal/local-wsl/dpo_final669.py` — 冻结的 DPO runner。
- `results/VERP-minimal/local-wsl/eval_dpo_final669.py` — 六题配对在线评测器。
- `results/VERP-minimal/kaggle-kernel/dpo-final669/` — Kaggle Draft Session notebook。
- `results/VERP-minimal/kaggle-assets/dpo-final669-inputs/pairs/` — 审计后的偏好对与报告。
- `results/VERP-minimal/kaggle-out/dpo-final669-evidence/` — 训练摘要与日志。
- `results/VERP-minimal/arms/grpo/dpo-final669-online/result.json` — 在线评测结果。
- `results/VERP-minimal/STATUS.md` — 完整交接与审计记录（工作日志，含历史失败结论）。

## 诚实边界

- 六题面板每题一个 seed，奖励提升由单题贡献，不能外推为整体能力提升。
- 没有新增严格成功；4/6 的上限未被突破。
- DPO 是叠加在 SFT-669 上的 LoRA 适配器，未合并为完整模型。
- 未实现 veRL 在线 GRPO，Final-200 Clean 全集未运行；历史盲测（另一条早期臂
  A2r）strict 49% 低于上游 step100 的 62%，不应与本报告模型混用。
- 上游 step100 权重未取得，上游数字为公开归档值，非本地逐字节复跑。
