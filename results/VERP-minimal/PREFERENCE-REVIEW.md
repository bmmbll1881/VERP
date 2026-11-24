# VERP 偏好数据实验综述 · 2026-11-24

## 研究目标

用 Reward v3 将长程购物的终局反馈转成可验证的动作偏好，检验离线 DPO 能否在 Final-200 Clean 上提升 SFT，并以更少的总 GPU 时间逼近同口径在线 GRPO 的增益。成本应包括采样、参考打分和训练。历史 Final-200 的上游 62% 属于归档口径。此前 A2r 在历史集实测 49%，Final-200 Clean 仍待验证。[实施指南](../../购物Agent-DPO版实施指南.md) · [历史盲测](STATUS.md#最终结果--200-题盲测完成两项指标均未达到上游基准)

## 本轮交付与结果

全量 SFT 从 v7 step 400 恢复至 669/669，最终 adapter 已回收，9 个归档成员通过 SHA-256 校验。两条采样路线均使用这份最终 adapter，按任务划分训练和开发集，经过 Reward v3、共享上下文和观测、后续动作分歧、奖励差及去重筛选。采样轮次的优化步数为 0。[全量 SFT](arms/sft-full/kaggle-out/draft-final-669/verp-full-sft-final-669.zip)

| 数据来源 | 采样结果 | 合格训练对与覆盖 | 开发对 |
| --- | --- | --- | --- |
| 最终 SFT 组内采样 | 36 条均有有效 Reward v3，耗时 39.3 分钟 | 1 对，任务 16042，奖励差 1.0708 | 0 |
| 最终 SFT RSI 回放 | 第 3 条轨迹遇到 SDPA 显存不足，记录了 3 条 | 0 对 | 0 |
| 较早 checkpoint-400 衍生策略的 RSI | 54 条中 45 条奖励有效 | 2 对，任务 53 和 147，奖励差 1.85 和 1.09375 | 0 |
| 早期全量 SFT GRPO-lite 的回收轨迹 | 单任务 4 条 | 0 对 | 0 |

组内采样的主要筛除原因是奖励缺少足够区分和分歧未发生在后续工具动作。早期单任务的四条轨迹也出现了奖励差异，仍未通过后续动作筛选。RSI 的最终 SFT 分支提前中止，当前数据无法比较两种采样方法在同等预算下的配对效率。旧 RSI 两对保留原策略来源。审计未发现跨来源重复对或盲测任务重叠。两份新数据均未通过 8 个训练对、覆盖 3 个训练任务和 2 个开发对的准入线。[组内采样归档](arms/grpo/kaggle-draft-fork/verp-sft669-preferences-grpo.zip) · [RSI 归档](arms/grpo/kaggle-draft-fork/verp-sft669-preferences-rsi.zip) · [旧 RSI 归档](arms/grpo/kaggle-draft-fork/verp-rsi-draft-evidence.zip) · [数据审计](arms/grpo/kaggle-draft-fork/sft669-preference-audit.json)

## 既有模型结果如何解读

- 最终 SFT 在固定六题严格成功 3/6，平均 Reward v3 为 0.4990。以它为起点的 GRPO-lite 完成一次更新，六题逐题持平。这个小规模对照只覆盖一次更新。[GRPO-lite 评估](arms/grpo/kaggle-draft-fork/full-sft-grpo-evidence.json)
- 较早的 GRPO-lite → DPO 冒烟使用独立旧 Stage A 池，完成一次更新。六题依旧为 3/6、0.4455。它验证了训练链路，本轮两路采样产物的下游收益仍待验证。[配对评估](arms/grpo/kaggle-draft-fork/paired-evidence.json)
- 更早的 45 步 DPO 实验在开发偏好对上提高 margin 0.03357，但六题严格成功从 4/6 降至 2/6，平均奖励从 0.6583 降至 0.1667。因此配对门槛、偏好 margin 和在线任务成绩需要分别验收。[历史实验](STATUS.md#continuation-update---2026-11-22-step-level-branch-audit)

## 后续判据

先取得可复验的配对产量与任务覆盖，记录可配对任务占比、组内成功与失败的混合程度、对数、奖励差以及每个合格对的采样时间。最终 SFT 的组内采样是零预热基线。短 GRPO 预热可作为单独的数据来源消融。未来比较各来源时，DPO 使用同一份原始全量 SFT 初始化和同一参考策略、训练设置与评测口径。两路各自带来下游收益后，再考虑合并。此轮实验结束于数据准备，DPO 逼近 GRPO 的结论仍待实测。[实施指南](../../购物Agent-DPO版实施指南.md)

北京时间 11 月 24 日 01:45:35，Kaggle 回读显示 `Draft Session off`、`0 Active Events`。轨迹、配对和诊断已保存在本地。[交接记录](STATUS.md#2026-11-24-preference-data-only-from-final-sft-669)
