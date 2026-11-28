# VERP｜长程购物 Agent 后训练

面向多约束购物任务，在包含 23,421 件商品的 ShopSimulator v2.1 环境中训练小模型完成搜索、商品比较、规格选择和下单。最终交付 DPO-v1，在 Final-200 Clean 上严格成功 131/200，Reward v3 均值 0.5202。

**Python · PyTorch · Qwen3.5-2B · LoRA SFT · Step-level DPO · 在线 GRPO**

[看演示](docs/demo.md#快速预览) · [复现](#运行与证据) · [技术说明](docs/POSTTRAINING.md)

仓库包含后训练代码、冻结评测协议与结果摘要。完整本地复跑需要另外准备模型权重和模拟器。

## 演示结果

| 输入或故障 | 可观察结果 |
| --- | --- |
| 六题在线面板，m0 与 DPO 臂共用同一基座、同一模拟器 | 平均最终奖励 0.5274 → 0.6392，严格成功保持 4/6，无退化。 |
| 任务 14141 原本重复搜索直到步数上限 | 终局改为部分成功，该题步数 18 → 8，guard 拒绝 5 → 0。 |
| 11 道 dev 偏好对做离线评分 | mean margin 0.1642 → 0.2331（+0.0689），wins 9 → 10，chosen logp 仅变化 −0.0037。 |
| Final-200 Clean 全量配对（冻结协议） | Reward v3 均值 0.4796 → 0.5202，Δ = +0.0406（95% CI [+0.0070, +0.0797]）；严格成功 127/200 → 131/200（McNemar p=0.219）。 |
| 200 题 Gemini 盲测 + 64 题正反序交换复跑 | 156/200 判平；44 道非平局交换一致 37/44（84.1%），一致题中 DPO 25 vs SFT 12（精确双侧二项 p=0.0470）。 |

[在线评测输出](results/VERP-minimal/arms/grpo/dpo-final669-online/result.json) · [训练摘要](results/VERP-minimal/server-out/dpo-final669-evidence/train_summary.json) · [Final-200 汇总](results/VERP-minimal/arms/grpo/final-clean-v1/summary.json) · [盲测结果](results/VERP-minimal/arms/grpo/final-clean-audit/blind_gemini_200/final_blind_result.md) · [交换复跑判定](results/VERP-minimal/arms/grpo/final-clean-audit/blind_gemini_200/run_20261125_swap/swap_consistency_report.md)

## 调用链

```mermaid
flowchart LR
    T["教师轨迹"] --> S["SFT-669 · 只监督动作 token"]
    S --> P["首个工具分歧截断<br/>共享前缀 · 终局重放"]
    P --> D["步级 DPO<br/>beta 0.1 · lr 5e-6"]
    D --> E["离线 margin 门禁<br/>11 dev 对"]
    D --> O["六题在线配对<br/>m0 vs DPO"]
    E --> R["可复核证据链"]
    O --> R
```

环境、工具协议与奖励由
[`shopping-grpo-longhorizon`](https://github.com/YYHDBL/shopping-grpo-longhorizon)
提供；本项目只做后训练与验收，不改动上游契约。

## 已实现能力

- **工具调用训练**。采用 LoRA + FP16，仅在助手动作 token 对应的位置计算 logits 和 loss，解决 8,192 token 上下文中全序列 logits 约占 12.68 GiB 导致的显存溢出。隔离 240 道冻结题，SFT-669 在独立 200 题终测上严格成功 127/200（63.5%），平均奖励 0.4796。
- **商品与规格决策优化**。在首个工具调用分歧处截断，保留共享上下文，经模拟器终局重放验证后得到 12 个训练偏好对和 11 个验证偏好对。DPO-v1 在冻结终测上严格成功 131/200，平均奖励升至 0.5202（配对奖励差 95% CI [+0.0070, +0.0797]）。
- **单卡在线强化学习**。在同一 NF4 基座挂载冻结参考 LoRA 和可训练策略 LoRA。第二轮启用 `causal-conv1d` 快速路径与跨任务批量 rollout，单轮耗时由 80.6 降至 27.8 分钟，峰值显存由 29.46 降至 17.75 GiB。GRPO-v1 终测严格成功 129/200，较 SFT-669 净增两题且原成功题均保持成功，平均奖励 0.4955。DPO-v1 以 131/200 和 0.5202 保持最终交付基线。
- **数值稳定性**。FP16 LoRA 在 NF4 上出现非有限梯度后改用 FP32 compute，冻结 `beta=0.1 / lr=5e-6 / seed=20261124`，上限 2 epoch、峰值 7.60 GiB；评测侧设 chosen-logp 硬停与 dev 回退早停。
- **双门禁验收**。离线偏好 margin、在线六题不退化、chosen logp 不坍塌三项同时判定，任一不过即回退到 m0。

## 运行与证据

- [复现手册](docs/demo.md) 包含 CPU 自测、WSL CUDA 预检和六题评测命令。
- [后训练说明](docs/POSTTRAINING.md) 记录训练契约、冻结终测和各路线对照。
- [项目交接](results/VERP-minimal/STATUS.md) 记录冻结资产校验值、归档和恢复路径。

## 目录

| 路径 | 用途 |
| --- | --- |
| `docs/POSTTRAINING.md` · `docs/demo.md` | 技术说明与演示手册：设计取舍、失败对照、面试追问点 |
| `s1_token_level_base.py` | 独立教学脚本：token mask、PPO clip 与 DPO pair loss |
| `results/VERP-minimal/local/` | DPO 训练、六题在线评测与配对统计代码 |
| `results/VERP-minimal/server-jobs/` · `server-assets/` | 服务器训练脚本与审计后的偏好对 |
| `results/VERP-minimal/server-out/` · `arms/` | 训练摘要、日志与在线评测结果 |
| `results/VERP-minimal/STATUS.md` | 结题交接与冻结资产 |

## 诚实边界

- 六题面板每题一个 seed，奖励提升由单题贡献，不能外推为整体能力提升。
- Final-200 Clean 已跑完：Reward v3 均值提升有统计支持，但严格成功 131 vs 127 的
  McNemar p=0.219，不能表述为严格成功率显著跃升。
- Gemini 盲测结论限定在一致非平局子集（DPO 25 vs SFT 12，p=0.0470）；156 平局与 7 道非平局翻转题均保留为不确定样本，不强行裁决。
- DPO-v1 从 SFT-669 初始化并继续训练，交付为更新后的完整 LoRA 适配器，推理时单独加载基座。
- 未实现 veRL 在线 GRPO；已补充单机 4080S 32G 轻量在线 GRPO-v1 验证（129/200，0.4955），作为 SFT-669 零回退稳健基线归档，主交付仍为 DPO-v1。历史盲测（另一条早期臂 A2r）strict 49% 低于上游 step100
  的 62%，不应与本报告模型混用。
- 上游 step100 权重未取得，上游数字为公开归档值，非本地逐字节复跑。
