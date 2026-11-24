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

**选择 DPO 的理由。** 在线 GRPO 需要 veRL / vLLM / Ray 和 96 GB 级 GPU 常驻；
当前可用资源是 6 GiB RTX 3060 加分时的 Kaggle T4 x2，且上游 step100 checkpoint 未取得。
离线 DPO 可以在冻结基座上做可审计的偏好对齐，是当前约束下更可验证的路线。

**偏好对构造（最关键的工程量）。** 不是按最终 reward 粗筛两条轨迹就配对，而是：

1. 同一任务、同一初始提示、奖励差 ≥ 阈值；
2. 还原共享的工具前缀，在**首个工具分歧**处截断，避免把已经不同的早期历史
   一起送进 loss；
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

## 4. 失败对照（这部分最能说明理解）

- **历史 45 步 DPO smoke**：离线 margin 也上升，但在线 strict 4/6→2/6、奖励
  0.6583→0.1667，chosen logp 坍塌且模型不再输出工具动作。说明只看离线 margin
  会误判，必须用在线终局做反证。
- **另一条早期臂 A2r 的历史盲测**：strict 49%、mean reward 0.3538，低于上游
  step100 的 62% / 0.5158。该结果属于旧臂，不是本报告的 SFT-669 + DPO 模型，
  两者不能混用。
- **本轮**：奖励增益集中在任务 14141（死循环 → 部分成功），其余五题终局不变；
  没有新增严格成功。结论应表述为“消除灾难性失败”，而非“整体购物能力提升”。

## 5. 面试可追问的点

- *为什么不用 GRPO？* 在线 rollout 需要常驻 96 GB GPU 与 veRL 资产；本轮用离线 DPO
  换取可审计的数据链和稳定训练，这是资源约束下的取舍，不是 GRPO 无效。
- *为什么 FP32 NF4 而不是 FP16？* FP16 LoRA 反向出现非有限梯度；NF4 加载省显存，
  FP32 compute 保数值稳定，7.60 GiB 峰值可在单 T4 上完成。
- *DPO 真的学到东西了吗？* 离线 margin 与在线终局同向、chosen logp 基本不变而
  rejected logp 下降，说明是相对概率重排而非压低优质回答；但样本量小，不外推。
- *还差什么？* Final-200 Clean 全集评测、双 Judge 四面板、逐任务 bad-case 归因，
  以及 veRL 在线 GRPO 对照。

## 6. 证据索引

- `results/VERP-minimal/kaggle-out/dpo-final669-evidence/train_summary.json`
- `results/VERP-minimal/arms/grpo/dpo-final669-online/result.json`
- `results/VERP-minimal/kaggle-assets/dpo-final669-inputs/pairs/`
- `results/VERP-minimal/STATUS.md`（完整工作日志，含历史失败与审计细节）
