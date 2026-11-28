# VERP｜长程购物 Agent 后训练

在 [`YYHDBL/shopping-grpo-longhorizon`](https://github.com/YYHDBL/shopping-grpo-longhorizon)
的 ShopSimulator v2.1 环境中，用教师轨迹做动作词元 SFT，再用步级 DPO 优化购物 Agent 的商品与规格选择。最终交付 DPO-v1，在 Final-200 Clean 上严格成功 131/200，Reward v3 均值 0.5202。受控 RSI 扩池实验完成后沿用这一基线。

**Qwen3.5-2B · QLoRA SFT · Step-level DPO · ShopSimulator v2.1 · Reward v3**

[看演示](docs/demo.md#快速预览) · [复现](#验收与复现) · [技术说明](docs/POSTTRAINING.md)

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

- **只监督动作 token**。SFT 阶段仅对助手动作 token 计损，mask 掉用户指令与环境观测，避免模型学会复述观测。从 full-SFT 中按验证指标冻结 step 669 适配器（权重 SHA-256 `965b3095…`）作为对齐基座。
- **可审计的偏好对**。按首个工具调用分歧截断、保留共享前缀，逐对重放真实模拟器确认终局，再按 strict-success × failure 配对，得到 12 train / 11 dev 对（11 / 8 个任务），通过原 8/3/2 准入线。
- **数值稳定性**。FP16 LoRA 在 NF4 上出现非有限梯度后改用 FP32 compute，冻结 `beta=0.1 / lr=5e-6 / seed=20261124`，上限 2 epoch、峰值 7.60 GiB；评测侧设 chosen-logp 硬停与 dev 回退早停。
- **双门禁验收**。离线偏好 margin、在线六题不退化、chosen logp 不坍塌三项同时判定，任一不过即回退到 m0。

## 本地运行

查看已归档的终测汇总与训练日志可直接从下表开始。在配置好的 WSL CUDA 环境中，可按演示页执行预检和六题配对评测。[复现命令](docs/demo.md#在-wsl-复现)

## 验收与复现

| 证据 | 实际覆盖 |
| --- | --- |
| [偏好对报告](results/VERP-minimal/server-assets/dpo-final669-inputs/pairs/pair-report.json) | `passed=true`，`require_replay=true`；12 train / 11 dev 对，train SHA-256 `c09e97bb…`，dev `8dcdc391…`。 |
| [训练摘要](results/VERP-minimal/server-out/dpo-final669-evidence/train_summary.json) · [训练日志](results/VERP-minimal/server-out/dpo-final669-evidence/dpo.log) · [SHA256SUMS](results/VERP-minimal/server-out/dpo-final669-evidence/SHA256SUMS) | `accepted=true`，2 epoch 正常结束，峰值 7.60 GiB；基座权重 `965b3095…`、配置 `e7a27758…` 与冻结值一致。 |
| [在线评测](results/VERP-minimal/arms/grpo/dpo-final669-online/result.json) | 六题两臂均 6/6 有效 Reward v3 终局；严格成功 4/6 vs 4/6，平均最终奖励 0.5274 → 0.6392，`online_no_regression` / `dev_margin_up` / `chosen_logp_not_collapsed` 全为 true。 |
| [Final-200 汇总](results/VERP-minimal/arms/grpo/final-clean-v1/summary.json) · [CPU 审计](results/VERP-minimal/arms/grpo/final-clean-audit/audit_summary.md) | 200 对完整轨迹；Δ = +0.0406，95% CI 不跨 0；严格成功 131 vs 127，McNemar p=0.219。 |
| [盲测结果](results/VERP-minimal/arms/grpo/final-clean-audit/blind_gemini_200/final_blind_result.json) · [交换复跑判定](results/VERP-minimal/arms/grpo/final-clean-audit/blind_gemini_200/run_20261125_swap/swap_consistency_report.json) | 200/200 有效答卷；156 平局、44 非平局；交换一致 37/44，一致子集 DPO 25 vs SFT 12，p=0.0470。 |
| [16 题退化归因](results/VERP-minimal/arms/grpo/final-clean-audit/followup/degradation_attribution_16.md) | 12 道 DPO 退化中 8 道长链路漂移、4 道规格过滤错误；4 道 SFT 退化中 3 道规格过滤错误、1 道过早终止搜索。 |
| [受控 RSI 终测](docs/POSTTRAINING.md#6-受控-rsi-结题) | 60 对候选在 Gate 2 从 17/32 到 21/32，Final-200 为 130/200，工具调用拦截从 10 次增至 41 次。 |
| [在线 GRPO-v1 验证](docs/POSTTRAINING.md#7-在线-grpo-v1-补充验证4080s-32g) | 4080S 单基座双 LoRA（32 题 × 2 epoch，G=4）；Final-200 Clean 129/200（+2/-0 vs SFT-669），Reward 均值 0.4955，8 次拦截。 |
| [交接与审计记录](results/VERP-minimal/STATUS.md) | 结题决定、冻结权重哈希与评测口径。 |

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
