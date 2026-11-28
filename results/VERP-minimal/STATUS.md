# VERP 项目交接

## 2026-11-28 结题

最终交付 **DPO-v1（a2）**。Final-200 Clean 严格成功 **131/200（65.5%）**，Reward v3 均值 **0.520177**，平均 7.345 步，10 次工具调用拦截。SFT-669 对照为 127/200、0.479568、7.57 步及 8 次拦截。奖励配对差 +0.0406，95% CI [+0.0070, +0.0797]。严格成功差异的 McNemar p=0.21875。[冻结终测汇总](arms/grpo/final-clean-v1/summary.json)

受控 RSI v5 的最佳 Gate 2 候选达到 21/32，Final-200 为 130/200，拦截增至 41 次。结题后停止扩池和训练。[受控 RSI 对照](../../docs/POSTTRAINING.md#6-受控-rsi-结题)

## 冻结资产

| 资产 | SHA-256 或版本 |
| --- | --- |
| DPO-v1 适配器 `server-out/dpo-final669-evidence/adapter/adapter_model.safetensors` | `75377f13cd4d855271042d57e9e0d7cd7ed227f70b0848e5baa147c8384efec2` |
| SFT-669 适配器 `arms/sft-full/server-out/draft-final-669/adapter/adapter_model.safetensors` | `965b3095672a5286289bea4cd13d2035e9784aa13c5a153f6fa248196e590f99` |
| Qwen3.5-2B 快照 | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| [240 题冻结红线](arms/grpo/rsi-step3/frozen_ids.json) | `8e077f81a62947355102cbde200ecd45ef9a4906f804ef8086ffeb2d16b06ee9`（实验用 CRLF 文件） · `796362c9eac135988227fe22c4b71a6f5c1e6038de408eeb9416dcfa3a35ab4a`（Git LF 内容） |
| ShopSimulator v2.1 商品源（23,421 件） | `57b10950a0064d16c81535a1d764a75879a508d250dde8a2a1787c5e6045559f` |

结题验收通过 WSL CUDA 预检、Final-200 配对统计自检与冻结权重哈希校验。

本地工作树保留 DPO-v1 及其 SFT-669 基座依赖。历史候选权重、运行目录和完整交接移至同盘仓库外归档，按原相对路径恢复。历史 Kaggle 运行资产已按此前授权清理。项目入口见 [README](../../README.md)，运行参数见 [复现手册](../../docs/demo.md)。
