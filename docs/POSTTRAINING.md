# 后训练技术说明：SFT → DPO

面向面试的技术说明。所有数字来自仓库内证据文件；历史失败结论与当前结论分开记录。

## 1. 任务与契约

长程购物 Agent：给定用户 Query，在 ShopSimulator v2.1 中多步调用工具（搜索、打开商品、
选规格、购买），在预算与硬约束下完成购买。环境给出确定性的 Reward v3 终局标签
（`gold_purchase` / `partial_alternative_purchase` / `repeat_loop` / `wrong_purchase` …）。
训练与评测共用同一商品索引和 Reward 版本，避免口径漂移。

## 2. SFT：让模型学会合法、完整的工具策略

**数据。** 教师模型在模拟器中真实执行动作，按 Reward v3 终局严格验收后才入池；
上游口径为 2,498 条原始轨迹 → 1,026 条通过 → 固定 1,000 条，切 800 train / 200 val，
并与 GRPO、Final-200 Clean 保持 task_id 零重叠。本仓库的 full-SFT 用 1,090/96 切分。

**Loss 设计。** 只在助手动作 token 上计算 loss，用户指令与工具观测全部 mask。
原因有两点：一是让模型学可执行策略而非背诵环境返回；二是显存——早期版本在
8192 上下文上对所有词表位置计算 logits，单步需约 12.68 GiB，直接 OOM；
改为只投影被监督的 action token 后才能稳定训练。

**适配器与选模。** LoRA + FP16，2 epoch，每 125 步留检查点；按验证指标冻结 step 669
（权重 SHA-256 `965b3095…`）作为后续对齐的固定基座。训练全程哈希固定，避免基座漂移。

**这一阶段我掌握的点**：数据验收口径、action-token mask 与显存/语义的双重动机、
LoRA 检查点选择，以及“SFT 提供主要能力增量、对齐只做边际改善”的经验判断。

## 3. DPO：为什么做、怎么做

**选择 DPO 的理由。** 当时计划的 veRL / vLLM / Ray 在线方案按 96 GB 级 GPU 常驻估算；
当前可用资源为本地有限算力，配合服务器（Tesla T4 双卡），且上游 step100 checkpoint 未取得。
离线 DPO 可以在冻结基座上做可审计的偏好对齐，是当前约束下更可验证的路线。

**偏好对构造（最关键的工程量）。** 不是按最终 reward 粗筛两条轨迹就配对，而是：

1. 同一任务、同一初始提示、奖励差 ≥ 阈值；
2. 还原共享的工具前缀，在**首个工具分歧**处截断，避免把已经不同的早期历史一起送进 loss；
3. 用真实模拟器重放分歧后的动作，验证双方都到达有效 Reward v3 终局；
4. 做 token 级对齐、去重、split 隔离，原准入线为 8 train 对 / 3 train 任务 /
   2 dev 对。

实际得到 12 train 对 / 11 任务、11 dev 对 / 8 任务，`require_replay=true`，全部通过预检。

**训练稳定性。** 沿用历史失败结论：FP16 LoRA 反向曾产生非有限梯度，本轮改用
FP32 NF4 compute，峰值 7.60 GiB；chosen logp 设 −0.15 硬停、dev margin 下降早停。
冻结 `beta=0.1 / lr=5e-6 / seed=20261124`，最多 2 epoch，避免调参污染验收。

**验收双门禁。**

- 离线：dev margin +0.0689、wins 9→10、win_flips 1、chosen logp Δ −0.0037（未坍塌）。
- 在线：六题配对评测，严格成功 4/6 持平，平均奖励 0.5274→0.6392；
  步数 10.17→7.83、guard 拒绝 5→0；三项 gate 全部为 true。

## 4. Final-200 Clean 与 Gemini 盲测去偏（DPO-v1 过审依据）

- 冻结推理协议：temperature=0、top_p=1、最大 35 步、单轮 512 tokens、上下文 24576、
  Reward v3、分母 200。
- 全量配对 200 题：Reward v3 均值 0.479568 → 0.520177，Δ = +0.040609；
  任务配对 bootstrap 95% CI [+0.0070, +0.0797]。严格成功 127 → 131，
  McNemar p=0.21875（不显著）；CPU 审计为 9 题上升、2 题下降、189 题持平。
- 200 题 Gemini 盲测：156 题判平（78.0%）；44 道非平局初判 DPO 29 / SFT 15。
- 只对轨迹不同的样本做正反序交换复跑（每 5 题新对话、题间 10 秒）：64/64 覆盖；
  非平局一致 37/44（84.1%），平局对照一致 16/20（80.0%）；一致子集 DPO 25 / SFT 12，
  精确双侧二项 p=0.0470。
- 7 道非平局翻转题冻结为盲测不确定/平局边际样本，不人工裁决偏袒任臂；与 12 道一致非平局 SFT 稳定胜出题合计 19 题，作为下一轮高信息量偏好对矿池。
  DPO-v1 据此过审归档并锁定 Current Best Baseline，SFT-669 保留为参考臂。
- veRL 在线 GRPO 仍未实现。

## 5. 失败对照（这部分最能说明理解）

- **历史 45 步 DPO smoke**：离线 margin 也上升，但在线 strict 4/6→2/6、奖励
  0.6583→0.1667，chosen logp 坍塌且模型不再输出工具动作。说明只看离线 margin
  会误判，必须用在线终局做反证。
- **另一条早期臂 A2r 的历史盲测**：strict 49%、mean reward 0.3538，低于上游
  step100 的 62% / 0.5158。该结果属于旧臂，不是本报告的 SFT-669 + DPO 模型，
  两者不能混用。
- **本轮六题面板**：奖励增益集中在任务 14141（死循环 → 部分成功），其余五题终局不变；
  没有新增严格成功。放在 Final-200 全量结果里看，结论应表述为“轨迹效率与边界决策上的温和改进”，而非“整体购物能力或严格成功率的显著跃升”。

## 6. 受控 RSI 结题

从首个工具分歧点采样，只比较同工具的商品选择（`open_product`）和规格选择（`select_option`）。入池要求 chosen 终局奖励为 1.0，且无 blocked、hint 或 fallback。240 题冻结红线与采样、训练隔离，按 `(task_id, message_index)` 跨批去重。五批累计 60 对，新批权重 1.5 倍，从 SFT-669 重新训练。

Gate 1 用 11 对离线样本检查归一化 margin 增量至少 0.01、chosen logp 变化至少 −0.1。Gate 2 包含用于过滤的 dev-16 和用于检验泛化的 canary-16，过线要求严格成功数不降且配对 Reward 差 95% CI 下界大于 0。终测用 Final-200 Clean。评测固定 Reward v3、`temperature=0.0` 和 `final_reward >= 0.999` 的严格成功口径。

早期采样的 20 对全部发生在导航或终局，追加训练后 Gate 2 的 32 题购买选择均未改变。首批 S1/S2 数据的 S1 样本中，66.7% 选择了搜索首位，40% 的 chosen 仍是负分。两轮终测共有 8 道负翻转重合。后续入池约束针对这些现象收紧。

| Gate 2 候选 | 严格成功 | Reward 差 | blocked 次数 | 判定 |
| --- | ---: | ---: | ---: | --- |
| v2，24 对 | 17/32 | +0.0000 | 0 | TIE_INCONCLUSIVE |
| v3，36 对 | 7/16（仅 dev） | +0.0000 | 0 | PASS_DEV16_HEALTHY |
| v4.2，48 对 | 17/32 | +0.0203 | 0 | TIE_INCONCLUSIVE |
| v4.3，48 对 | 18/32 | +0.0501 | 3 | TIE_INCONCLUSIVE |
| v5，60 对，3 epoch | 18/32 | +0.0486 | 0 | TIE_INCONCLUSIVE |
| v5，60 对，4 epoch，NLL 0.02 | 18/32 | +0.0379 | 3 | TIE_INCONCLUSIVE |
| v5，60 对，4 epoch，NLL 0 | 21/32 | +0.1623 | 5 | PASS_NET_WIN |

| Final-200 Clean 模型臂 | 严格成功 | Reward 均值 | blocked 次数 | 相对 DPO-v1 翻转 |
| --- | ---: | ---: | ---: | ---: |
| SFT-669 | 127/200 | 0.4796 | 8 | — |
| **DPO-v1** | **131/200** | **0.5202** | **10** | — |
| 增量 DPO `e866b645` | 131/200 | 0.5169 | 21 | +11 / −11 |
| DPO-v2，48 对，NLL 0.05 | 126/200 | 0.4819 | 5 | +4 / −9 |
| RSI v5，60 对，4 epoch，NLL 0 | 130/200 | 0.5369 | 41 | +9 / −10 |

RSI v5 在 Gate 2 的 dev 与 canary 各多通过 2 题，合计 17/32 → 21/32，Reward 差 +0.1623，95% CI [+0.0548, +0.2896]。Final-200 上的严格成功差为 −1 题（McNemar p=1.000），Reward 差 +0.0167，95% CI [−0.0386, +0.0749]，另有 7 题无购买终局。Gate 2 加入 NLL 0.02 后，blocked 从 5 降到 3，严格成功从 21/32 降到 18/32。这组对照显示了当前配置下的格式稳定性与严格成功权衡，最终交付 DPO-v1。[结题记录](../results/VERP-minimal/STATUS.md)

## 7. 在线 GRPO-v1 补充验证（4080S 32G）

在远端 4080S 32G 上采用**单基座 NF4 + 双 LoRA**（`ref` 冻结 SFT-669，`policy` 可训练、`lora_dropout=0.0`）验证轻量在线 GRPO：
- **算法与数值稳定**：Dr.GRPO 零方差组过滤（`std < 0.05` 跳过，不做 std 除法）、FP32 计算 PPO-clip（`clip_eps=0.2`）与 KL 惩罚（`beta=0.04`，`lr=1.5e-6`），Rollout 使用 `float16` 推理、更新切回 `float32`；首次更新前 `old_logps` 与 `new_logps` 最大绝对误差 `0.000000e+00`。
- **数据隔离与规模**：从 `train.jsonl` 严格排除 240 题冻结红线后采样 32 题，训练 2 epoch、`G=4`；Epoch 2 启用 `causal-conv1d` fast path 与跨题合批（`batched_rollout.py`），总耗时 1666 秒、峰值显存 `17.75 GiB`，`kl=1.33e-5` 零熔断完成。
- **Gate-6 与 Final-200 Clean**：Gate-6 上 `m0`、`epoch-1`、`epoch-2` 均为 3/6（0.498958、0 拦截），按规则选定 `epoch-2/adapter`（SHA-256 `a66c969c…`）。Final-200 Clean 三臂横向对比如下：

| 模型臂 | 严格成功 (/200) | Reward v3 均值 | 平均步数 | 拦截次数 | 相对 SFT-669 |
| --- | ---: | ---: | ---: | ---: | --- |
| SFT-669 | 127/200 (63.5%) | 0.479568 | 7.570 | 8 | — |
| **DPO-v1** | **131/200 (65.5%)** | **0.520177** | **7.345** | 10 | +4 (+5/−1), Δ=+0.0406 |
| GRPO-v1 | 129/200 (64.5%) | 0.495458 | 7.460 | 8 | +2 (+2/−0), Δ=+0.0159 |

GRPO-v1 相对 SFT-669 取得净胜 `+2/-0`（McNemar `p=0.500`，Reward 95% CI `[0.0000, +0.0410]`），拦截维持 8 次。DPO-v1 保持为交付基线。三臂逐题轨迹、统计和训练日志见本地归档 `VERP-grpo-v1-20261128` 下的 `results/VERP-minimal/arms/grpo/`，DPO 与 SFT 原始终测轨迹位于工作树的 `arms/grpo/final-clean-v1/`。

### GRPO-v1 与 DPO-v1 的差异

- **有效训练信号有限。** GRPO 每题采样 4 条轨迹，使用终局奖励计算组内优势，再将该优势分配给轨迹中的助手动作 token。两轮 64 个任务组中有 33 个因组内奖励标准差低于 0.05 被过滤。训练每条轨迹最多 20 步，终测上限为 35 步。DPO 的 12 个训练偏好对经过模拟器终局重放验证，并在第一个工具分歧处截断，监督直接落到具有共同上下文的动作选择上。任务覆盖、监督粒度和采样预算是此次差异的候选解释。[偏好对报告](../results/VERP-minimal/server-assets/dpo-final669-inputs/pairs/pair-report.json)
- **GRPO 的策略变化更小。** 按 Final-200 的任务 ID 对齐，以工具名和参数序列与 SFT-669 比较，GRPO 改变了 21 题的工具序列和 3 题的终局奖励，DPO 分别改变了 69 题和 11 题。GRPO 的 KL 为 `2.29e-6 → 1.33e-5`，两轮采样严格成功率均为 37.5%，Gate-6 三个检查点均为 3/6。这些观测与小幅策略更新一致。各因素的贡献需要消融实验才能估计。
- **差距集中在少数购买结果。** DPO 独胜 5 题，其中 GRPO 有 2 题买错商品、2 题只获得部分购买奖励、1 题奖励不可验证。GRPO 独胜 3 题，DPO 在这 3 题均只获得部分购买奖励。8 个严格成功分歧题贡献了 DPO 相对 GRPO 的平均奖励差中的约 0.0199，全量差为 0.0247。严格成功的配对 McNemar `p=0.727`，奖励差的配对 95% CI 为 `[-0.0116, +0.0656]`（DPO 减 GRPO）。结论限于本次预算和冻结评测。

## 8. 面试可追问的点

- *为什么交付 DPO-v1？* DPO-v1 在冻结终测上通过了更多任务，并取得更高的平均奖励。单机 GRPO-v1 验证了 32 GiB 级显存下在线训练的可行性。
- *为什么 FP32 NF4 而不是 FP16？* FP16 LoRA 反向出现非有限梯度；NF4 加载省显存，
  FP32 compute 保数值稳定，7.60 GiB 峰值可在服务器（Tesla T4 双卡）上完成。
- *DPO 真的学到东西了吗？* 离线 margin 与在线终局同向、chosen logp 基本不变而
  rejected logp 下降，说明是相对概率重排而非压低优质回答；但样本量小，不外推。
- *为何保留 DPO-v1？* RSI v5 过了 32 题门禁，到了 200 题终测少过 1 题，工具调用拦截多出 31 次。

## 9. 证据索引

- `results/VERP-minimal/arms/grpo/grpo-v1/train_summary.json`
- `results/VERP-minimal/arms/grpo/grpo-v1-gate6/gate6_summary.json`
- `results/VERP-minimal/arms/grpo/grpo-v1-final-clean/comparison_sft_dpo_grpo.md`

- `results/VERP-minimal/server-out/dpo-final669-evidence/train_summary.json`
- `results/VERP-minimal/arms/grpo/dpo-final669-online/result.json`
- `results/VERP-minimal/server-assets/dpo-final669-inputs/pairs/`
- `results/VERP-minimal/arms/grpo/final-clean-v1/summary.json`
- `results/VERP-minimal/arms/grpo/final-clean-audit/audit_summary.md`
- `results/VERP-minimal/arms/grpo/final-clean-audit/blind_gemini_200/final_blind_result.json`
- `results/VERP-minimal/arms/grpo/final-clean-audit/blind_gemini_200/run_20261125_swap/swap_consistency_report.json`
- `results/VERP-minimal/arms/grpo/final-clean-audit/followup/degradation_attribution_16.md`
- `results/VERP-minimal/STATUS.md`（结题交接与冻结资产）
