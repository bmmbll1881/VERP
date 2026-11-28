# VERP 项目交接

## 维护与复现

GitHub 首页的项目描述按冻结记录更新，明确 SFT 使用 LoRA + FP16，补充 SFT-669 终测基线及 GRPO 两轮耗时、显存和终测选型依据。[项目首页](../../README.md#已实现能力)

配对评测共用冻结面板校验和报告渲染，判定自测共用四组场景的数据构造。CPU 门禁与依赖说明见[复现手册](../../docs/demo.md#cpu-检查)。

仓库外的 `VERP-lean-20261128` 按项目相对路径保存撤下的历史上传包、盲评运行目录和诊断过程文件。原样移回对应路径即可恢复，文件清单在归档根目录。GRPO 已有归档中的重复副本在工作树中收敛为交付适配器，本机权重和 Final-200 配对自测所用原始轨迹继续保留。复核盲评时，冻结盲图和任务事实按原路径取自 `VERP-closeout-20261128/worktree/`。

## 2026-11-28 在线 GRPO-v1 增补验证

在远端 4080S 32G 上完成单基座双 LoRA（`ref` 冻结 SFT-669 + `policy` 可训练）在线 **GRPO-v1**（Dr.GRPO 零方差过滤 `std < 0.05` + FP32 PPO-clip/KL，32 题 × 2 epoch，G=4）：
- 训练零熔断完成：Epoch 1 `reward_mean=0.2513`、`kl=2.29e-6`；Epoch 2（`causal-conv1d` fast path + 跨题合批）`reward_mean=0.2752`、`kl=1.33e-5`、峰值显存 `17.75 GiB`。`arms/grpo/grpo-v1/train_summary.json` · `arms/grpo/grpo-v1/grpo.log`
- **Gate-6 选模**：`m0`、`epoch-1`、`epoch-2` 均为 3/6 严格成功、均值 0.498958、0 拦截，选定 `epoch-2/adapter`。`arms/grpo/grpo-v1-gate6/gate6_summary.json`
- **Final-200 Clean**：GRPO-v1 严格成功 **129/200（64.5%）**，Reward v3 均值 **0.495458**，平均 **7.460** 步，**8** 次工具拦截。相对 SFT-669（127/200，0.479568）实现零回退净胜 **+2（+2/-0，McNemar p=0.500）**，Reward 配对差 +0.0159（95% CI [+0.0000, +0.0410]）；相对 DPO-v1（131/200，0.520177）差 −2（+3/−5，McNemar p=0.727）。DPO-v1 仍为当前最佳交付基线。`arms/grpo/grpo-v1-final-clean/summary.json` · `arms/grpo/grpo-v1-final-clean/comparison_sft_dpo_grpo.md`

逐题归因、奖励差区间和训练信号覆盖见[后训练说明](../../docs/POSTTRAINING.md#grpo-v1-与-dpo-v1-的差异)。本次发布按 `tier_decision.py --files 3 --irreversible --gate stable` 判为 T3。

## 2026-11-28 结题

最终交付 **DPO-v1（a2）**。Final-200 Clean 严格成功 **131/200（65.5%）**，Reward v3 均值 **0.520177**，平均 7.345 步，10 次工具调用拦截。SFT-669 对照为 127/200、0.479568、7.57 步及 8 次拦截。奖励配对差 +0.0406，95% CI [+0.0070, +0.0797]。严格成功差异的 McNemar p=0.21875。[冻结终测汇总](arms/grpo/final-clean-v1/summary.json)

受控 RSI v5 的最佳 Gate 2 候选达到 21/32，Final-200 为 130/200，拦截增至 41 次。结题后停止扩池和训练。[受控 RSI 对照](../../docs/POSTTRAINING.md#6-受控-rsi-结题)

## 冻结资产

| 资产 | SHA-256 或版本 |
| --- | --- |
| DPO-v1 适配器 `server-out/dpo-final669-evidence/adapter/adapter_model.safetensors` | `75377f13cd4d855271042d57e9e0d7cd7ed227f70b0848e5baa147c8384efec2` |
| GRPO-v1（epoch-2）适配器 `arms/grpo/grpo-v1/epoch-2/adapter/adapter_model.safetensors` | `a66c969cf38542ffa6ee0a2a727c95b2f60dc9f7273256888ad6bf0fe6e1f64d` |
| GRPO-v1（epoch-1）适配器 `arms/grpo/grpo-v1/epoch-1/adapter/adapter_model.safetensors` | `92e51bfe78fa3c57972d2eecdfcc631928a9b6e821b7480e7423bd41e7ab4002` |
| SFT-669 适配器 `arms/sft-full/server-out/draft-final-669/adapter/adapter_model.safetensors` | `965b3095672a5286289bea4cd13d2035e9784aa13c5a153f6fa248196e590f99` |
| Qwen3.5-2B 快照 | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| [240 题冻结红线](arms/grpo/rsi-step3/frozen_ids.json) | `8e077f81a62947355102cbde200ecd45ef9a4906f804ef8086ffeb2d16b06ee9`（实验用 CRLF 文件） · `796362c9eac135988227fe22c4b71a6f5c1e6038de408eeb9416dcfa3a35ab4a`（Git LF 内容） |
| ShopSimulator v2.1 商品源（23,421 件） | `57b10950a0064d16c81535a1d764a75879a508d250dde8a2a1787c5e6045559f` |

结题验收通过 WSL CUDA 预检、Final-200 配对统计自检与冻结权重哈希校验。

本机 Ubuntu-22.04 的 Hugging Face 缓存保留上述 Qwen3.5-2B 快照，目录为 `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc/`。工作树保留 SFT-669、DPO-v1、GRPO-v1 epoch-2 三个交付适配器，权重均通过冻结 SHA-256 校验。GRPO 训练与终测另存同盘归档 `VERP-grpo-v1-20261128`。历史候选权重、运行目录和完整交接移至同盘仓库外归档，按原相对路径恢复。历史 Kaggle 运行资产已按此前授权清理。项目入口见 [README](../../README.md)，运行参数见 [复现手册](../../docs/demo.md)。
