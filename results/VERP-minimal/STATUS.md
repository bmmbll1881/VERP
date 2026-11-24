# VERP 最小轮 DPO/RSI 状态汇总（2026-11-21）

## 一句话结论

环境、真实 SFT、评测门禁、on-policy 采样、偏好对构造和 A4 截断预检都已跑通；**DPO 训练本身尚未产出结果**，RSI 与 GRPO 未开始。v6 配对审计发现首个分歧集中在第一次搜索，不能直接用当前 A4 数据启动第二轮训练。当前没有任务在跑。

## 已完成（含可复核证据）

1. **S0 环境与数据**：ShopSimulator v2.1 固定提交 `13d2b636c0725d4e0c738b8c2eb1eb3b7592bae5`，商品索引 23,421 条；SFT/GRPO/Final-200 的 `task_id` 两两零重叠；Reward v3 三查与上游 18 项测试通过。
2. **真实 SFT（不是 8 条冒烟）**：从 725 条可对齐教师轨迹中按 70 分钟预算取 183 条，QLoRA fp16、max_length 8192、action-token-only loss、lr 1e-4、1 epoch。结果：train loss `0.4233`，耗时 56.0 分钟，峰值 `13.03 GiB`。
   - 适配器：`arms/sft/sft-adapter.tar.gz`，SHA-256 `ea71736e885a8babfba27ff51b819ea95951b5d7eaeab5db9da45048fb277b66`
   - Kaggle 数据集：`lllll188/verp-sft-183`
3. **策略门禁**：vLLM fp16（GPU1、24576 上下文、`gpu-memory-utilization 0.65`、max-num-seqs 4、max-num-batched-tokens 8192）。任务 `15655` 得 `1.0`，`2773` 得 `-0.1854`；均为 `done`、Reward v3、`reward_valid=true`。
4. **采样与配对**：8 个训练任务 + 3 个 dev 任务，K=4 后扩到 K=8。
   - 训练：64 条轨迹，57 有效，29 唯一对，3 个可配对任务（`2807`、`15719`、`18398`），ρ=0.375，μ=9.67。
   - dev：24 条轨迹，18 有效，17 唯一对，2 个可配对任务（`2773`、`18338`），ρ=0.667。
   - 轨迹与配对：`arms/sft/rebuilt/resume065/`
5. **A2 轨迹级 DPO：未训练**。按 8192 token 对齐过滤后不足 8 对 / 3 任务，脚本按硬门禁退出；这是保留的独立失败结论，不能与 A4 混写。
6. **A4 step-level DPO：预检通过，训练未完成**。按首个 `tool_calls` 分歧截断，保留共同前缀；29/29 训练对、17/17 dev 对可生成样本。
   - 脚本：`arms/dpo-step/dpo.py`（单文件自包含，SHA-256 `f5288235ecf915957935ec1310db8afe6b06863ff4b1c27dbbfeafd9d0944517`）
   - 曾启动到 `STEP 1 11`（loss 0.6921），随后 Kaggle 交互会话断开，进程丢失；没有 `train_summary.json`、adapter 或 dev margin。

## 未完成

- DPO 训练结果（`train_summary.json`、逐 epoch margin、`dpo-adapter.tar.gz`）。
- RSI-1 闭环。
- GRPO 对照。
- 统一评测与 `comparison.md`。
- Final-200 Clean 全程未运行。

## 当前阻塞与根因

- 今晚 Kaggle 交互会话通过 Tabbit 操作不稳定：多次出现 `ERR_CONNECTION_CLOSED` 与草稿保存异常，cell 无法可靠提交/读取，DPO 进程随会话断开。
- 已确认不是算法或数据问题；依赖与路径问题已修复（tokenizers 0.23.3、transformers 5.20.2、显式 source/model 路径、返回值约定）。
- 新增 v6 审计（363 train / 42 dev）确认标签方向有效，但所有现有配对的首个动作分歧都在第一次 `search_products`（assistant index 2）。A4 因而主要监督搜索词选择，最终奖励却来自整条轨迹，存在 task-specific 搜索词记忆、dev margin 下降的风险。该机制解释仍是推断，未做实验验证。
- v6 的 `_tool_sig` 将 transport-only 的 tool-call `id` 纳入签名。`kaggle-assets/dpo.py` 已修正为只比较 `function.name` 与解析后的 `arguments`。`pair_audit.py` 的比较也已同步修正，重跑后标签和分歧统计未变，因而这项修正本身不能解决首搜分歧问题。
- WSL 本机实测 v6 配置单步约 8 秒，峰值 allocated 3.99 GiB、reserved 4.31 GiB，无 OOM。可作为快速试验环境。
- 从现有 768 条 M0 轨迹按 reward gap ≥0.5 且首个分歧发生在后续 assistant 动作筛选，train 仅 56 对、dev 5 对。该数量不足以支持可靠的 DPO 训练和验证，因此不能只把截断位置后移后直接开训。

## 资源清单

### 本地

- 规格：`E:\PycharmProjects\VERP\experiments\minimal-dpo-rsi\SPEC.md`
- SFT 适配器：`results/VERP-minimal/arms/sft/sft-adapter.tar.gz`
- 训练日志与摘要：`results/VERP-minimal/arms/sft/`（`train_summary.json`、`adapter.log`、`merge.log`、`plan.json`）
- 采样与配对：`results/VERP-minimal/arms/sft/rebuilt/resume065/`（`train-pairs.jsonl`、`dev-pairs.jsonl`、`pairs_diagnostics.json`、`sample.log`）
- A4 脚本：`results/VERP-minimal/arms/dpo-step/`（`dpo.py`、`build_step_examples.py`、`download.py`）
- 阶段 B 打包：`results/VERP-minimal/kaggle-kernel/package_stage_b.py`（`build` / `verify` / `selftest`）
- 上游检出（固定提交）：`results/VERP-minimal/upstream/`
- Kaggle CLI：`results/VERP-minimal/kaggle-client/`；凭据 `C:\Users\LENOVO\.kaggle\kaggle.json`
- 总状态：`results/VERP-minimal/state.json`、`SHA256SUMS`

### Kaggle

- 适配器数据集：`lllll188/verp-sft-183`（66 MB，含 adapter、processor、tokenizer）
- 旧 8 条冒烟适配器：`lllll188/verp-minimal-m0`（仅作历史，不要用）
- 交互 notebook：`https://www.kaggle.com/code/lllll188/notebook7b6beacee6/edit`
- 环境要点：vLLM 0.25.1；`gpu-memory-utilization 0.65`；合并模型在 `/kaggle/working/verp-minimal/sft/merged`；依赖目录 `sft/deps23`。

## 下一步（推荐路线）

先完成 **step-level 配对方案审计**，再决定是否启动训练：

1. 使用 `results/VERP-minimal/kaggle-out/v6/pairs/m0-trajectories.jsonl`，在同任务、共享前缀的轨迹中构造后续动作偏好候选。
2. 先审计候选的关键动作类型、reward gap、每任务/每 split 数量、轨迹复用和前缀一致性。避免用最终分歧动作截断并把已不同的早期搜索历史同时送入 loss。
3. 只有 train/dev 都有足够的跨任务配对，且截断编码确有 chosen/rejected 差异时，才改造训练脚本并做小规模本地试跑；随后按下方固定验收线决定 DPO 是否通过。
4. 若现有轨迹仍凑不出有迁移可能的后续动作 pair，回到采样器设计，生成共享有效前缀但后续动作结果分化的轨迹；不以当前 v6 首搜词 pair 继续训练。
5. DPO 得出有效结论后再做 RSI-1，最后做 GRPO 对照。

## 验收标准（不得事后放宽）

- A4：dev 唯一对平均长度归一 margin 提升 **≥0.01**，且至少 **1 对** win 翻转；同时报唯一对数、逐 epoch 与显存。
- 低于该线就判未通过并如实写；不得用 +1e-5 量级判通过。
- A2 保持「8192 对齐后不足 8 对/3 任务」的独立失败记录。
- Final-200 Clean 未运行，不得混入任何结论。

## 运行注意

- 本地同步大文件会被截断（已出现 0 字节 `.part` 与半截 JSON）；以 Kaggle 文件或 API 输出为准。
- 若交互 notebook 仍开着 GPU 且无 cell 在跑，建议手动把 Accelerator 改回 None 节省配额；API kernel 不依赖它。
- 停止后台任务时，`TaskStop` 只停包装层，codex 子进程可能 detached；需要同时杀 codex 进程树。

## 最近一次会话续接（2026-11-21）

- 已修复 `kaggle-assets/dpo.py::_tool_sig`，忽略 tool-call `id`，比较工具名和解析后的参数。
- 已修复 `kaggle-out/v6/pair_audit.py` 对工具动作的签名比较，并重跑审计。标签方向仍有效；已处理样本中 train 19/314、dev 1/36 编码完全相同，分歧仍全部在首次搜索。
- 已将首搜记忆风险与本地显存实测写入本状态文件。
- **下一步**：先实现只读的 step-level 候选配对审计，按共享前缀和后续关键动作分歧报告样本量及分布；预检通过后再决定改训练脚本和启动本地小跑。依赖为 `m0-trajectories.jsonl` 中存在足够的同任务轨迹。验证方式为报告各 split 的有效 pair 数、不同 task 数、前缀一致率、chosen/rejected 编码差异率和奖励差分布。

## 最新续接 · v6 后续动作审计已完成

- 在 WSL 用现有合并模型的 processor 和训练用 8192-token 编码器运行 `kaggle-out/v6/step_audit.py ~/verp-merged`（项目环境，PYTHONPATH 指向 kaggle-assets/src），退出码 0。源轨迹 ID 唯一，train/dev 任务无交集。
- 640/128 条 train/dev 轨迹中，551/115 条满足原采样器的 done 和有效 v3 奖励条件。同任务、同初始提示、奖励差 ≥0.5、首个工具分歧在已共享的工具动作之后且双方都有工具调用，得到 40/2 对。此口径单独报告，不能沿用历史粗筛的 56/5 作为有效样本数。
- 加上原配对器的严格成功对失败标签后为 31/1 对。分歧前实际模型提示完全相同的有 17/31 和 1/1。通过 8192 编码且两侧不同的为 17/17 和 1/1，去重后不变，无反向边。
- train 的每任务对数为 4595×1、5533×1、21742×2、15305×3、21215×1、17311×1、23022×1、11348×2、1588×1、16042×2、2572×1、19661×1。31 条不同轨迹中 29 条使用一次、1 条两次、1 条三次。奖励差 min/median/max 为 0.8531/0.9563/1.8500。8 对是打开不同商品，另外 9 对涉及选规格或查看商品信息。
- dev 仅任务 17955 的 1 对，两条轨迹各使用一次，分歧是打开不同商品，奖励差 1.0885。未达到原脚本 dev 至少 2 对的门槛，也无法验证跨任务泛化。未启动训练。
- 下一步先验证 `kaggle-assets/sample.py` 中已有的 `VERP_BRANCH_SOURCE` 共享前缀分支入口，优先补 dev 的不同任务。用独立输出目录做小规模冒烟，确认重放相同前缀和观测，再从分歧动作分别 rollout 到有效终局。重采后重跑审计，验证跨任务覆盖、前缀一致、编码差异及原预检门槛，再决定是否小跑 DPO。

## 最新续接 · 共享首搜前缀在本机真实模拟器回放通过

- WSL 重建 ShopSimulator 索引，包含 23,421 件商品，源商品数据 SHA256 与 Stage 0 一致（57b10950a0064d16c81535a1d764a75879a508d250dde8a2a1787c5e6045559f）。模拟器本次验证后已停止。
- 用 sample.py 的 VERP_BRANCH_SOURCE 入口串行回放 dev 任务 17955 的两条历史后续动作，输出在 kaggle-out/v6/branch-replay-IyxoHb/sample/。首搜动作用锚点，观测由真实模拟器返回，两条 prefix_verified 均为 true。后续首次分歧是打开不同商品，两条都到达有效 v3 终局，utility 分别为 1.0 和 -0.08846153846153845，与原轨迹一致。
- 本次只替代模型端的接口就绪检查、用合并模型本地 tokenizer 计算观测 token 数并回放已记录的模型输出。没有新增模型生成轨迹。前一次回放输出 branch-replay-zLAaBs 的 sample 因 /tokenize 未启动而失败，其中 anchors.jsonl 用作成功回放的历史输入。成功回放中的 PAIR_GATE False 属于单 dev 任务、无 train 的回放配置，新数据门槛仍未通过。
- 下一步部署兼容 /v1/models、/v1/chat/completions、/tokenize 的真实模型服务，按原采样配置优先为 17955 之外的 dev 任务采样。WSL 的 verp-env 未发现 vLLM CLI，运行时实际可用性需先验证。真实生成至少两条且前缀、奖励均有效后，扩大采样并重跑 8192 编码审计和原门槛；门槛通过后再开 DPO。

## 最新续接 · 本机真实模型生成首个后续动作

- WSL 的 verp-env 确认没有 vLLM，已有 Transformers 和 bitsandbytes。用现有 ~/verp-merged、NF4 4-bit 权重及 FP16 计算直接在 RTX 3060 Laptop 上完成真实推理；短输入峰值 allocated 1939 MiB。
- 使用 dev 任务 7436 的历史首搜前缀、项目工具 schemas 和合并模型的 chat template，3629 token 输入真实生成了 open_product(asin=664431184348)，峰值 allocated 2396 MiB。原始输出在首个闭合 tool_call 之后续写了 user/tool_response 文本，后续接入需限制生成边界并验证参数解析。
- 此次只执行单步模型推理，未执行该动作、未生成有效新终局、未通过配对门槛。优先复用 Kaggle 已验证的 vLLM 服务配置以维持采样口径；若改用本机 NF4 做完整冒烟，要单独记录量化差异，验证首个工具块截断、前缀一致和真实模拟器终局，勿将其和原 vLLM 数据直接混用。

## 最新续接 · WSL 真实 NF4 分支冒烟通过

- 原 sample.py 在真实 ShopSimulator 对 dev 7436 跑完两条 NF4 rollout。核对产物，两条 prefix_verified=true、status=done、reward_valid=true，utility 都为 1.0。Sol 报告共生成 14 次后续动作、峰值 allocated 2533 MiB，进程均已退出。
- 两条动作序列相同，dev 偏好对为 0，PAIR_GATE=False，采样退出码 3。产物在 local-wsl/nf4-smoke-7436-r2/sample/。NF4 只用于本机冒烟；Kaggle 正式采样仍使用 vLLM，DPO 未启动。
- 用 wsl.exe -d Ubuntu-22.04 -- bash /mnt/e/PycharmProjects/VERP/results/VERP-minimal/local-wsl/nf4_branch_smoke.sh <新的绝对输出路径> 7436 可复跑。Kaggle 打包和启动预检由 Codebuddy Code 继续负责。

## 最新续接 · 4h/3.5h 预算与有界分支首阶段（2026-11-21，本地，未跑 GPU）

- 交付阻塞已修：`kaggle-kernel/run.py` 默认预算 570min → 210min（3.5h 检查点），并把 240min 设为 SPEC §7 的会话硬上限（超过直接拒绝启动）；`precheck.py` 的预算判断从「≤11h/12h」改为「≤4h」，并用 v6 实测速率给计划定尺。当前 62 项检查、0 失败（1 项既有 WARN：适配器归档缺 `adapter-members.json`，归档 SHA-256 仍校验）。
- 阶段选择：`VERP_PHASES=sample|dpo|all`，默认 `sample`。`sample` 只跑 Simulator + vLLM + 采样，不跑 DPO、不产出也不宣称 DPO 结果；`dpo` 只做 merge + DPO，配对目录来自挂载数据集（显式路径 → `**/pairs_diagnostics.json` 回退 → 缺失报错）。
- 修掉误报成功：v6 的 `dpo.py` 返回 0 但 `train_summary.json.accepted=false`，旧 `run.py` 仍打印 `PIPELINE OK`。现在只有 `accepted is True` 才 exit 0；配对门槛失败 3、DPO 跑完未过验收 4、检查点/时间盒推迟 2、缺产物或异常 1，`PIPELINE OK` 仅 exit 0 打印。
- 有界计划是 `run.py` 里的常量 `BOUNDED_PLAN`：dev 8 个（7444、9558、14900、17955、15813、15802、14726、18172，按 v6 奖励分布和有效奖励率选），train 12 个（4595、5533、21742、15305、21215、17311、23022、11348、1588、16042、2572、19661，v6 step 审计中已出现「共享动作之后分歧」的任务），K=8，共 160 条 rollout。precheck 校验它是冻结任务池子集、dev/train 不重叠、20/20 有首搜锚点。
- 样本规模核对（v6 实测单价 ×1.25 余量）：启动 677.9s（assets 1.4 + env 40.3 + merge 117.9 + serve 518.3）；采样 20580.2s / 768 = 26.8s/条；DPO 6693.9s / (314×2) = 10.66s/配对-epoch。stage A 预测 677.9 + 160×26.8×1.25 ≈ 6038s = 100.6min，210min 窗口余量 ×2.09；stage B 预测 300 + 24×8×10.66×1.25 ≈ 47.6min，90min 预算内；`all` 的采样窗口 120min，余量 ×1.19。
- **DPO 对数上界更正（2026-11-21）**：上面 24 对是「每任务 2 对」的历史情景估算，不是 K=8 的上界。`sample.py::preferred()` 枚举同一任务内 strict-success × failure 的全部组合，K=8 时每任务最多 `floor(K²/4)=16` 对，12 个 train 任务的理论上界是 192 对；`dpo.py` 也不截断到 24。按同一单价，192 对 ×8 epoch ≈ 346min，超过 90min DPO 预算和 210min 阶段 B 窗口。这是事前容量不确定性：Stage A 未采样前不得把它当作 Stage A 失败，也不缩减/丢弃已采到的 pair。打包后以实际 raw train 对数作阶段 B 计时参考，只报告。
- 3.5h 检查点：计划终点 210min 即检查点，240min 为硬上限；过 210min 不再启动 DPO（`deferred_checkpoint`，exit 2）并保留已有产物。正常速率下 bounded 计划约 100min 结束，所以检查点只在实际变慢时触发；触发后不会自动缩 dev（采样已发生），只写 `checkpoint_hit`，缩减计划属于重跑决策。阶段 3（RSI-1）本就不在这两个会话内启动，到点即停等价于 SPEC 的「先落盘、停 GPU、报告」，不会为了赶后续阶段越过 4h。
- 有界首阶段提前止损：`sample.py` 分支模式在 dev split 结束后若 dev 唯一对 <2，写部分 `pairs_diagnostics.json`（`stopped=dev_gate_before_train`）并 exit 3，不再花 40+min 采 train。该文件位于 `verp-dpo-assets` 数据集，需 `datasets version` 后才生效；不更新时只是回到完整 160 条有界采样，仍不越过 4h。单 dev 任务的 NF4 冒烟（train 为空）不触发该早停，行为不变。
- 本次未跑 GPU、未上传、未改远端、未读凭据、未再委派。v6 的 `accepted=false` 仍是 DPO 的独立失败结论，未被改写。

### 回 Kaggle 的命令（尚未执行）

```powershell
Set-Location 'E:/PycharmProjects/VERP/results/VERP-minimal'
# 0) 本地验证（无 GPU）。打包自测包含阶段 B 的 dry-run。
python kaggle-kernel/precheck.py
& {
    $names = 'VERP_DRY_RUN','VERP_BRANCH_SOURCE','VERP_WORK','VERP_TMP','VERP_PHASES'
    $saved = @{}
    foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
    try {
        $tempRoot = Join-Path $env:TEMP ('verp-dry-' + [guid]::NewGuid().ToString('N'))
        $env:VERP_DRY_RUN = '1'
        $env:VERP_BRANCH_SOURCE = 'off'
        $env:VERP_TMP = Join-Path $tempRoot 'tmp'
        foreach ($stage in 'sample','all') {
            $env:VERP_PHASES = $stage
            $env:VERP_WORK = Join-Path $tempRoot $stage
            python kaggle-kernel/run.py
            if ($LASTEXITCODE -ne 0) { throw "VERP $stage dry-run failed ($LASTEXITCODE)" }
        }
    } finally {
        foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process') }
    }
}
python kaggle-kernel/package_stage_b.py selftest

# 1) 先把当前 kaggle-assets 发布成新的 verp-dpo-assets 数据集版本。
#    本地 branch-aware sample.py + m0 首搜 anchors + src/ 包尚无远端证据；旧 v6 版本不支持
#    这次的分支交付。除已确认远端 latest 与本地 kaggle-assets 字节一致（含 src.zip 内容）外，
#    这一步必须在阶段 A push 之前完成。kaggle-assets 同时含兜底代码和 src/ 包，必须 -r zip：
#    run.py 的 asset_directory 会解压数据集里的 src.zip，默认 -r skip 会丢掉 src/。
kaggle-client/bin/kaggle.exe datasets version -p kaggle-assets -r zip -m "stage A: branch-aware sample.py + dev gate + src"

# 2) 阶段 A：有界分支采样，GPU T4 x2，服务端 4h 超时
kaggle-client/bin/kaggle.exe kernels push -p kaggle-kernel --accelerator NvidiaTeslaT4 -t 14400
kaggle-client/bin/kaggle.exe kernels status lllll188/verp-a4-dpo
kaggle-client/bin/kaggle.exe kernels output lllll188/verp-a4-dpo -p kaggle-out/stage-a

# 3) 只有 completion.status=passed 且 pair_gate=true 才打包；否则 packager 直接拒绝
python kaggle-kernel/package_stage_b.py build --stage-a kaggle-out/stage-a --out kaggle-out/stage-b-package
python kaggle-kernel/package_stage_b.py verify --package kaggle-out/stage-b-package

# 4) 上传私有 pairs 数据集（扁平文件，-r skip；首次 create，后续 version 二选一）
kaggle-client/bin/kaggle.exe datasets create -p kaggle-out/stage-b-package/pairs-dataset -r skip -q
# 后续刷新：
# kaggle-client/bin/kaggle.exe datasets version -p kaggle-out/stage-b-package/pairs-dataset -r skip -q -m "stage A refresh"

# 5) 阶段 B：GPU T4 x2 + 4h 服务端超时；kernel 自身仍拒绝 >240min
kaggle-client/bin/kaggle.exe kernels push -p kaggle-out/stage-b-package/kernel --accelerator NvidiaTeslaT4 -t 14400
kaggle-client/bin/kaggle.exe kernels status lllll188/verp-a4-dpo-stage-b
kaggle-client/bin/kaggle.exe kernels output lllll188/verp-a4-dpo-stage-b -p kaggle-out/stage-b
```

- 阶段 A 产物：`pairs/{train,dev}-pairs.jsonl`、`pairs/pairs_diagnostics.json`、`pairs/m0-trajectories.jsonl`、`completion.json`（含 `pair_gate`、`plan`、`checkpoint_hit`、`status`）。
- 阶段 B 产物：`train_summary.json`（含 `accepted`）、`diagnostics.json`、`dpo-adapter.tar.gz`、对齐后的 `train-pairs.jsonl`/`dev-pairs.jsonl`。
- 门槛没有放宽：采样/DPO 的 8/3/2 与 `margin_delta≥0.01`、`win_flips≥1` 均原样保留。
- 阶段 B exit 4 表示 DPO 跑完但未过验收线，按既有规则如实记录，不算成功；exit 2 表示被检查点/时间盒推迟，可再续跑一次。
- 每次会话结束仍需确认 Accelerator=None 并写进报告。

## 最新续接 · Stage B 打包流程、owner 与 T4×2 参数修正（2026-11-21，本地，未跑 GPU）

- **owner 统一为 `lllll188`（五个 l）**：`kernel-metadata.json`、`dataset-metadata.json`、`precheck.py` 和本文件其余位置本来就是五个 l；命令块里有 3 处误写成四个 l 的同一 kernel id，已全部改正。`precheck.py` 新增 `metadata.owner` 与 `metadata.dataset_owner` 精确检查，四个 l 的 id/source 会在本地预检直接失败。
- **必要资产版本已核对**（都来自本地文件和 metadata，不联网）：
  - Kaggle CLI `2.2.5`（`kaggle-client/bin/kaggle.exe --version`）。
  - 阶段 B 依赖：vLLM `0.25.1`、transformers `5.20.2`、tokenizers `0.23.3`、base model `Qwen/Qwen3.5-2B`；`merge.py` 前会卸掉 `torchao`，按 `run.py` 的固定顺序安装。
  - 上游固定提交 `13d2b636c0725d4e0c738b8c2eb1eb3b7592bae5`；商品索引 SHA-256 `57b10950a0064d16c81535a1d764a75879a508d250dde8a2a1787c5e6045559f`。
  - SFT 适配器 `arms/sft/sft-adapter.tar.gz` SHA-256 `ea71736e885a8babfba27ff51b819ea95951b5d7eaeab5db9da45048fb277b66`，与 `state.json.sft_followup.adapter_sha256` 一致；打包时会重新校验。
  - 数据集 id：`lllll188/verp-dpo-assets`、`lllll188/verp-sft-183`、新增 `lllll188/verp-stage-a-pairs`。
- **实际 CLI 调用与 T4×2**：`kernels push --accelerator NvidiaTeslaT4` 在 CLI 2.2.5 的帮助里就是 GPU T4 x2；`-t 14400` 把服务端会话超时钉在 4h。阶段 A/B 的 metadata 都加了 `"machine_shape": "NvidiaTeslaT4"`。代码仍按双卡分配：merge 走 `CUDA_VISIBLE_DEVICES=0`，vLLM 走 `CUDA_VISIBLE_DEVICES=1`，vLLM 参数保持 24576 上下文、`gpu-memory-utilization 0.65`、max-num-seqs 4、max-num-batched-tokens 8192；本机 `gpu.txt` 记录为两张 15360 MiB T4。
- **数据集上传形态**：`verp-dpo-assets` 的根文件（`dpo.py`/`sample.py`/`tasks.json`/`merge.py`）必须逐个上传，同时 `src/` 必须以 `src.zip` 形式存在——`run.py` 的 `asset_directory` 会优先找 `src/`，找不到就解压 `src.zip`。因此 `datasets version -p kaggle-assets` 必须带 `-r zip`；默认 `-r skip` 会跳过 `src/`，阶段 A/B 都会在 import `shopping_grpo` 时失败。`verp-sft-183` 是扁平适配器文件；`verp-stage-a-pairs` 也是扁平文件，二者用 `-r skip`，不需要也不应该再套一层 zip。
- **新增 `kaggle-kernel/package_stage_b.py`**（SHA-256 `57bbdbd055b4b4d6664c7bdaee652abb69483e6b958259d2d29c7cebff791dd9`）：
  - `build --stage-a <dir> --out <dir>`：只接受新 `run.py` 产出且 `completion.status=passed`、`stage=sample`、`pair_gate=true`、`dpo_accepted=null`、`missing=[]`、`total_minutes<=240`、`session_cap_minutes=240`、`checkpoint_minutes=210` 的阶段 A。
  - 门槛原样：train pairs ≥8、train pairable tasks ≥3、dev pairs ≥2；同时校验 train/dev 任务不重叠。
  - 校验 `pairs_diagnostics.json[split].sha256` 与 `train-pairs.jsonl`/`dev-pairs.jsonl` 一致（`dpo.py` 运行时也会断言），并校验行数与 `pairs` 字段一致。
  - 校验 `run.log` 里 `report()` 记录的四个产物 SHA-256 与实际文件一致；任一缺失/不一致都拒绝打包。
  - 生成 `pairs-dataset/`（**扁平布局**：四个 pair 文件在数据集根，另有 `stage-a-completion.json`、`stage-a-run.log`、`stage-a-provenance.json`、`dataset-metadata.json`、`SHA256SUMS`）和 `kernel/`（只含改过默认阶段的 `run.py` + stage-B metadata）。
  - 只把 `DEFAULTS["VERP_PHASES"]` 从 `sample` 改为 `dpo`；生成件与源 `run.py` 的 diff 只有这一行。240min cap、210min 检查点、8/3/2 门槛和 160 条有界计划都不改；源码若被改成 300min 会拒绝打包。
  - 生成 `package.json`（资产版本、适配器哈希、门槛、限制、命令）和 `commands.txt`，命令显式带 `NvidiaTeslaT4`、`-t 14400`、`-r skip` 和五个 l 的 owner。
  - 不调用 Kaggle、不读凭据、不上传；`datasets create` 与 `datasets version` 只作为文本命令给出，由人执行。
- **本地 fixture 正反检查**：`python kaggle-kernel/package_stage_b.py selftest` 共 29 项全部通过。正向覆盖：fixture 阶段 A 打包、私有 dataset/kernel metadata、T4×2、240/210、文件逐字节复制、13 个包的 SHA256SUMS、stage-B dry-run（exit 0，`PLAN dev=8 train=12 k=8 rollouts=160`）、生成 kernel 跑 `precheck.py`。反向覆盖：缺 completion、status 非 passed、pair_gate false、stage 非 sample、已跑 DPO、missing 非空、300min、diagnostics 未过、train/dev 门槛不足、缺 pair 文件、缺 m0、pair SHA 不符、行数不符、run.log 缺行/哈希不符、train/dev 重叠、300min kernel 源码、被篡改的包、运行时 241min。`precheck.py` 自身为 62 项检查、0 失败（1 项既有 WARN）。
- **限制与注意**：
  - 当前没有新 `completion.json` 格式的阶段 A 产物；旧 v6 的 completion 没有 `status/pair_gate/stage` 字段，packager 会拒绝。必须先按新 `run.py` 跑完阶段 A。
  - 阶段 A 的私有 pairs 数据集用扁平布局，因此 `run.py` 的 `STAGE_A_DEFAULT` 改为 `/kaggle/input/verp-stage-a-pairs`；显式 `VERP_STAGE_A_PAIRS` 仍可指向任意 `pairs/` 目录。这样不依赖 Kaggle 挂载时解压 `pairs.zip`，也避免与 `verp-dpo-assets/resume065/pairs_diagnostics.json` 产生回退歧义。
  - 本地没有记录三个数据集的 version number，默认打包不写版本后缀（Kaggle 运行时取 latest，不是严格可复现）。包内 `SHA256SUMS` 已固定实际字节，可核对上传的是同一份文件；需要按 Kaggle 版本固定时用 `build --pairs-version N --assets-version N --adapter-version N`，生成的 `dataset_sources` 会写成 `owner/slug/N`，并记录在 `package.json`。
  - `datasets create` 在 slug 已存在时会失败；首次用 create，之后用注释里的 `datasets version`。两者都必须带 `-r skip`，否则 CLI 会跳过目录或文件布局不符合预期。
  - 本次仍未启动任何远端 kernel、未上传、未读凭据、未跑 GPU；Accelerator 状态未改变。
- **下一步**：先执行命令块第 1 步（`datasets version -p kaggle-assets -r zip`）把当前资产发成新版本，再跑阶段 A（`--accelerator NvidiaTeslaT4 -t 14400`）；只有 kernel exit 0 且 `completion.status=passed`/`pair_gate=true` 才执行 `package_stage_b.py build`，否则停止并改采样计划。资产更新不再是无条件可选项；远端上传是否成功仍待人工或在本地任务之外验证，本仓库只记录命令和前置条件。

## 最新续接 · 两阶段交付复验修复（2026-11-21，本地，未跑 GPU、未上传、未读凭据）

- **容量预检更正**（`kaggle-kernel/precheck.py:358-375`，原 353 行的错误上界）：旧代码把 `2 × 12 = 24` 对当成 K=8 的上界。现保留该 24 对历史情景为 `plan.dpo_fit` 的原判据（文本标注 `historical scenario`），新增 `plan.dpo_capacity` 用 `floor(K²/4)=16` 对/任务 × 12 train 任务 = 192 对，按 10.6591s/配对-epoch × 8 epoch × 1.25 余量 + 300s 启动，报 346.1min。该项是 **WARN 不是 FAIL**，措辞写明「Stage A 未采样前不算失败、`dpo.py` 保留全部 pair」。
- **只读 raw 对数**（`precheck.py:376-390`，CLI `--stage-a DIR`）：若给下载后的阶段 A 目录（`pairs/train-pairs.jsonl` 或扁平 `train-pairs.jsonl`），`plan.dpo_raw` 只报 raw 对数与阶段 B 预测时间，不修改、不丢弃任何 pair。用 `--stage-a kaggle-assets` 实测报 29 对 → 56.5min。
- **阶段 A 前置命令**：命令块第 1 步改为必做并注明理由——本地 branch-aware `sample.py`、m0 首搜 anchors 和 `src/` 尚无远端证据，旧 v6 版本不支持这次分支交付；只有确认远端 latest 与本地 `kaggle-assets` 字节一致时才可跳过。命令保持单行、`-r zip`、owner `lllll188`；未改 T4×2 与 `-t 14400`。
- **打包器 task 集合断言**（`kaggle-kernel/package_stage_b.py:216-226`）：pair 文件里的实际 `task_id` 集合必须等于 diagnostics 的 `pairable_tasks`，否则拒绝。反例 `pair-task-set` 把 8 条 train 行全部改成 task 4595 并重算 `sha256` 与 `run.log`（行数、哈希均自洽），仍被拒，消息同时列出两边集合。
- **`verify_package` 空 sums**（`package_stage_b.py:468-512`）：先解析两份 `SHA256SUMS`，要求分别覆盖 `PACKAGE_SUMS_FILES`（13 项）与 `DATASET_SUMS_FILES`（7 项）后再逐个校验；清空两份文件时以 `does not cover` 拒绝，不再报 0 文件通过。构建端改用同一组常量，避免两处清单漂移。
- **验证结果**：`python kaggle-kernel/precheck.py` → 63 项检查、0 失败、2 WARN（既有 `adapter.hash_pin` + 新增 `plan.dpo_capacity`），`plan.dpo_fit` 仍为 24 对 → 47.6min PASS；`python kaggle-kernel/package_stage_b.py selftest` → 31 项全过（新增 `pair-task-set`、`hollow-sums`）。此前记录的 62 项是加这两项之前的计数。
- 此次保留了 8/3/2 门槛、`margin_delta≥0.01`/`win_flips≥1`、8 dev + 12 train 计划与 K=8（160 rollout）、240min 上限 / 210min 检查点、8 epoch 上限、owner、T4×2。
- **剩余风险**：若对齐后仍接近 192 个 train 对，按历史速率估计 8 epoch 超过 210min。实际能完成的 epoch 数取决于编码后对数、当次速率和早停。`plan.dpo_capacity` 为启动前提示。远端 `verp-dpo-assets` 版本及挂载内容待验证。

## 最新续接 · 两阶段交付独立复验（2026-11-21，本地）

- Stage A 本地启动条件通过。回 Kaggle 时先发布或确认当前 `verp-dpo-assets` 版本包含分支采样器、m0 锚点和 `src.zip`，再按上面的 PowerShell 命令提交 `NvidiaTeslaT4 -t 14400`。本机 CLI 2.2.5 的参数解析、请求构造和 `src.zip` 打包都用离线替身走通，Stage A/B 请求均带 T4×2 和 14400 秒。未上传、未启动远端或新 GPU 任务，尚待核对远端挂载、实际配额、镜像依赖和 GPU 分配。
- 在 Windows 执行 `python -B "$env:TEMP/verp-independent-review.py"` 可复跑独立检查。用 `kaggle-out/v6/pairs/m0-trajectories.jsonl` 的历史 rollout 替代新采样，其余用当前 `run.py` 和 `sample.py` 生成产物。160 条回放得 116 train 对（12 个任务）和 42 dev 对（6 个任务），`completion.json` 标记 `passed`，`run.log` 的 4 个 SHA-256 与实际产物一致，`build` 和 `verify` 通过（13 项）。分支早停回放在 64 条 dev rollout 后 exit 3，train 未开始，打包拒绝。独立产物在 `%TEMP%/verp-independent-2g5w8qhh/`，这些数值只验证契约。
- WSL 用本机 `~/verp-merged` processor 执行原 `dpo.py` 的 8192 对齐和门槛，在加载权重前停止。真实编码输出 97 train 对、12 train 任务、36 dev 对；仅保留 1 个 dev 对时按 8/3/2 拒绝。复验脚本 `%TEMP%/verp-independent-dpo.py`，诊断 `/tmp/verp-align-xj5fzog6/`。用源 `write_summary()` 验证 `margin_delta=0.01`、`win_flips=1` 的边界，两者任一低于门槛即拒绝。包装器实测通过、未达标和超时状态分别返回 0、4、2，后两者均无 `PIPELINE OK`。
- Stage B 自动解析限定到 `verp-stage-a-pairs`，覆盖 Kaggle 的直接和分层挂载，拒绝只有 `resume065` 的输入。显式覆写只接受实际存在的配对目录。当前预检 64 项、0 失败、2 WARN（适配器包内哈希清单缺失与 DPO 容量估算），自测 31 项全过。Stage A / Stage B dry-run 接受 240min，拒绝 240.01/241min。采样预算估计约 100.6min。Stage B 应对正式 Stage A 产物重跑 `python kaggle-kernel/precheck.py --stage-a kaggle-out/stage-a` 估时，并以真实对齐及训练结果判定。
- 首轮复跑旧版自测时，它内部执行过 `kaggle.exe --version`，该 CLI 在解析参数前尝试认证，无法确认当时是否隐式读取了本地配置。复验未主动访问凭据文件或展示内容。打包器现直接从本地源码读取 CLI 版本，之后的 CLI 验证隔离了认证和网络。

## 最新续接 · 阶段 A 已提交（2026-11-21 UTC）

经用户授权发布 verp-dpo-assets 并提交阶段 A。首次上传的通用 Google API 端点超时；本次上传进程改用 Cloud Storage 上传端点后成功。Kaggle datasets status 返回 ready，远端清单显示 06:51 UTC 更新的 sample.py（12225 字节）、m0-trajectories.jsonl（74561113 字节）和已展开的 src/shopping_grpo/。
Kaggle 成功创建 lllll188/verp-a4-dpo kernel v7，提交参数 NvidiaTeslaT4、14400 秒；提交后两次查询均为 QUEUED。后续先查 v7 状态，避免重复提交。终止后下载该版本输出，核验日志、completion.json、pair_gate 和配对文件，再判断阶段 B；本轮授权至阶段 A。

## 最新续接 · Stage A v7 完成及本地打包验收（2026-11-21 UTC）

- 使用 `results/VERP-minimal/kaggle-client/bin/kaggle.exe kernels status lllll188/verp-a4-dpo` 只查询既有 kernel；观察到 `RUNNING` 后每约 60 秒轮询，最终于本地 16:57:26 +08:00 返回 `KernelWorkerStatus.COMPLETE`。未重复提交任务。
- 用 `kaggle.exe kernels output lllll188/verp-a4-dpo/7 -p results/VERP-minimal/kaggle-out/stage-a -o` 下载并固定检查 v7 输出。文件在 `kaggle-out/stage-a/` 与 `kaggle-out/stage-a/pairs/`。
- `completion.json`：`stage=sample`、`status=passed`、`pair_gate=true`、`dpo_accepted=null`、`missing=[]`、`total_minutes=210.0`、`checkpoint_hit=false`。Stage A 未运行 DPO。
- `pairs_diagnostics.json`：train 104 对、9 个 pairable tasks；dev 35 对、5 个 pairable tasks。日志记录 `STAGE sample exit=0 pair_gate=True` 及 `RESULT status=passed sampling_exit=0 dpo_exit=None missing=0`。诊断哈希与日志相符：train `ff71fe3c27ee18a20d0be5178ac0577a256e32589a2f94927ec6d3a9c70d6654`；dev `b7a713700282c6ee42d5f614c52c0297e3696f2e23a167001c56ca7621d4fe38`；diagnostics `abd2a1af3fbb71390d0fb3937c840f8e38073238d0f39ae9350a901e5dfe564c`；m0 trajectories `4c0cd0a015cdda8fe79a9c560985ff058660f2d2de9c21fac48f0a99e60b2504`。
- 有效通过后执行 `python results/VERP-minimal/kaggle-kernel/precheck.py --stage-a results/VERP-minimal/kaggle-out/stage-a`：65 项、0 失败；2 WARN 为既有 `adapter.hash_pin` 缺失及 104 个 raw train pairs 的 8 epoch 时间估算（189.8min，供 Stage B 参考）。
- 执行 `python results/VERP-minimal/kaggle-kernel/package_stage_b.py build --stage-a results/VERP-minimal/kaggle-out/stage-a --out results/VERP-minimal/kaggle-out/stage-b-package` 成功；执行 `python results/VERP-minimal/kaggle-kernel/package_stage_b.py verify --package results/VERP-minimal/kaggle-out/stage-b-package` 成功，验证 13 个文件。此处仅构建并验证本地 Stage B 包，未提交 Stage B kernel、未发布数据集。
- 日志含 FlashAttention v2 不支持当前设备的 ERROR 文本，但 vLLM 随后以可用后端继续采样并以 exit 0 完成；该行不是本次任务失败。另有清理阶段强杀一个残留进程及一个 semaphore 警告，不影响 completion 或配对门禁。

## 最新续接 · v7 状态检查（2026-11-21）

- 使用本地 Kaggle CLI 查询现有 `lllll188/verp-a4-dpo`：`& .\results\VERP-minimal\kaggle-client\bin\kaggle.exe kernels status lllll188/verp-a4-dpo`，退出码 0，返回 `KernelWorkerStatus.RUNNING`。本次没有重复提交、下载输出或发布数据集。
- v7 仍在运行，`results/VERP-minimal/kaggle-out/stage-a` 尚未下载本次版本输出，`completion.json`、`pair_gate`、日志和配对文件尚待核验。当前不运行 `precheck.py --stage-a` 或 `package_stage_b.py build/verify`。
- 未完成项：待任务完成后再次查询同一 kernel，下载该版本输出至 `kaggle-out/stage-a` 并核验；仅当阶段 A 明确通过，再执行记录的 precheck 和 Stage B build/verify。阶段 B kernel 未提交，数据集未发布。

## Continuation update — 2026-11-21 08:32:58 UTC

- Re-queried only the existing kernel `lllll188/verp-a4-dpo` with `results/VERP-minimal/kaggle-client/bin/kaggle.exe kernels status lllll188/verp-a4-dpo` after three additional one-minute waits. Each query exited 0 and returned `KernelWorkerStatus.RUNNING`.
- No output was downloaded because the kernel is not terminal. `results/VERP-minimal/kaggle-out/stage-a` remains unverified for this v7 run. `completion.json`, `pair_gate`, `run.log`, and expected pairing files remain pending.
- `precheck.py --stage-a`, Stage B package build, and package verification were not run because Stage A completion was not established. No dataset was published and no Stage B kernel was launched.

## Continuation update — 2026-11-21 08:45:06 UTC

- Continued monitoring only the existing kernel `lllll188/verp-a4-dpo` using `results/VERP-minimal/kaggle-client/bin/kaggle.exe kernels status lllll188/verp-a4-dpo` for ten additional one-minute polls. Every poll exited 0 and returned `KernelWorkerStatus.RUNNING`.
- No output was downloaded because v7 remains non-terminal. The v7 `completion.json`, `pair_gate`, `run.log`, and expected pairing files remain unverified.
- `python kaggle-kernel/precheck.py --stage-a`, Stage B package build, and package verification remain pending because Stage A completion was not established. No dataset was published and no Stage B kernel was launched.

## Continuation update — 2026-11-21 08:57 UTC

- Queried only the existing `lllll188/verp-a4-dpo`; after 60-second terminal polls it returned `KernelWorkerStatus.COMPLETE`. No duplicate submission occurred. Downloaded the explicit v7 output with `kaggle.exe kernels output lllll188/verp-a4-dpo/7 -p results/VERP-minimal/kaggle-out/stage-a -o`.
- v7 `completion.json` reports `stage=sample`, `status=passed`, `pair_gate=true`, `dpo_accepted=null`, `missing=[]`, and `total_minutes=210.0`. Diagnostics report 104 train pairs across 9 pairable tasks and 35 dev pairs across 5 pairable tasks. `run.log` says `STAGE sample exit=0 pair_gate=True` and `RESULT status=passed sampling_exit=0 dpo_exit=None missing=0`. Downloaded pair artifacts' SHA-256 values match the four `SHA256` lines in `run.log`.
- `python results/VERP-minimal/kaggle-kernel/precheck.py --stage-a results/VERP-minimal/kaggle-out/stage-a` exited 0 with 65 checks and 0 failures. It reported 2 WARNs for missing adapter member hash pin and the 104-pair Stage B duration estimate.
- `python results/VERP-minimal/kaggle-kernel/package_stage_b.py build --stage-a results/VERP-minimal/kaggle-out/stage-a --out results/VERP-minimal/kaggle-out/stage-b-package` exited 0. `python results/VERP-minimal/kaggle-kernel/package_stage_b.py verify --package results/VERP-minimal/kaggle-out/stage-b-package` exited 0 and verified 13 files. This is a local package only. No Stage B kernel was submitted and no dataset was published.
- Kaggle output logs include a FlashAttention v2 unsupported-device error followed by successful sampling via an available backend; the stage exited 0 with the passing completion record. Shutdown also logged one killed residual process and a leaked semaphore warning.

## Continuation update — 2026-11-21 09:15:47 UTC

- Continued querying only lllll188/verp-a4-dpo; the next poll returned exit 0 with KernelWorkerStatus.COMPLETE.
- Downloaded that kernel's output with kaggle-client/bin/kaggle.exe kernels output lllll188/verp-a4-dpo -p kaggle-out/stage-a. Downloaded completion.json, 
un.log, erp-a4-dpo.log, and all expected pairs/ files: 	rain-pairs.jsonl, dev-pairs.jsonl, m0-trajectories.jsonl, and pairs_diagnostics.json.
- completion.json evidence: status=passed, pair_gate=true, missing=[], stage=sample, checkpoint_hit=false, plan.rollouts=160.
- Ran python kaggle-kernel/precheck.py --stage-a kaggle-out/stage-a: exit 0, 65 checked, 0 failed. It reported one existing warning for absent adapter member hash pin and one DPO capacity warning, with no failures.
- Ran python kaggle-kernel/package_stage_b.py build --stage-a kaggle-out/stage-a --out kaggle-out/stage-b-package: exit 0. The generated package reports Stage A passed with 104 train pairs and 35 dev pairs.
- Ran python kaggle-kernel/package_stage_b.py verify --package kaggle-out/stage-b-package: exit 0, iles=13, kernel id lllll188/verp-a4-dpo-stage-b, dataset id lllll188/verp-stage-a-pairs.
- No dataset was published and no Stage B kernel was submitted. Stage B execution remains intentionally pending under the authorization limit.

## Continuation update - 2026-11-21 Stage B Kaggle attempt

- Read the latest handoff first. Stage A v7 remains terminal and accepted: `completion.json` reports `status=passed`, `pair_gate=true`, `dpo_accepted=null`, `missing=[]`; diagnostics report 104 train pairs across 9 pairable tasks and 35 dev pairs across 5. Local `kaggle-out/stage-b-package` was already built and verified with 13 files.
- Read-only live checks showed no searchable `lllll188/verp-stage-a-pairs` dataset and no `lllll188/verp-a4-dpo-stage-b` kernel. Existing prerequisite datasets `verp-dpo-assets` and `verp-sft-183` were present according to the independent Codebuddy check.
- Authorized private dataset creation was attempted once with `kaggle-client/bin/kaggle.exe datasets create -p kaggle-out/stage-b-package/pairs-dataset -r skip -q`. It failed after a resumable upload timeout on `dev-pairs.jsonl`: `HTTPSConnectionPool(host='www.googleapis.com', port=443): Max retries exceeded with url: /upload/storage/v1/b/kaggle-data-sets/o?uploadType=resumable ... ConnectTimeoutError ...`. No dataset appeared in a follow-up search.
- One retry was justified as a transient network failure and failed at the same `dev-pairs.jsonl` Google upload with the same `ConnectTimeoutError`. No further retry was made. No Stage B kernel was submitted, no GPU run occurred, and no remote visibility was changed.
- Independent Codex Sol review confirmed Stage A and package evidence, found no Stage B `train_summary.json`, DPO diagnostics, or `dpo-adapter.tar.gz`, and noted the configured package targets `NvidiaTeslaT4` (T4 x2) with `-t 14400`. DPO acceptance therefore remains unverified.
- Remaining gaps are the failed private dataset publication, unsent Stage B kernel, GPU execution, terminal outputs, training summary, diagnostics, acceptance thresholds, and adapter artifact. Exact provider errors above are preserved.

## Continuation update - 2026-11-21 09:49 UTC - Stage B v1 live

- Re-verified the existing Stage B package: 13 files, unchanged 8/3/2 gates. The first live dataset status request returned 403. The owner list then showed the dataset updated at 09:48:13.580 UTC and a second status request returned `ready`. Downloaded `lllll188/verp-stage-a-pairs/1` via the existing Kaggle CLI. All eight downloaded files matched local SHA-256 values, including `dev-pairs.jsonl` and `SHA256SUMS`. Live metadata reported `isPrivate=true`.
- A direct HTTPS probe to the original Google upload host timed out after 10 seconds. No dataset create/version command was issued in this coordinator run because the desired private v1 had already appeared and matched the verified package. The prior handoff records two failed attempts. The successful upload command and its attempt count have not been independently observed here.
- The first read-only Stage B kernel status request returned `kernels.get` denied. A later request found it running and the owner list showed first run time 09:48:47.233 UTC. Explicit v1 status returned `RUNNING` and v2 returned HTTP 404 at verification time. Pulled v1 with metadata. It is private, uses `NvidiaTeslaT4`, has all three expected dataset sources, and the source SHA-256 matches the verified package. No duplicate submit was issued. The server-side timeout flag has not been independently verified from the remote readback.
- Pending: monitor existing v1 to terminal, download versioned output, and verify completion, training summary, diagnostics, acceptance, adapter, and logs.

- Execution provenance confirmed from the concurrent authorized Codex Sol execution trace. A single recovery invocation of `kaggle-client/bin/kaggle.exe datasets create -p kaggle-out/stage-b-package/pairs-dataset -r skip -q` completed at 09:48:15 UTC with exit 0. The remote `ready` read and v1 hash comparison establish publication. Including the prior failed commands, the recorded total is three create invocations. The trace shows one `kaggle-client/bin/kaggle.exe kernels push -p kaggle-out/stage-b-package/kernel --accelerator NvidiaTeslaT4 -t 14400`, which returned `Kernel version 1 successfully pushed` at 09:48:46 UTC. The coordinator adopted and monitored that run.
- Codebuddy Code independently returned `ready`, eight matching file sizes, 13 verified package files, and 66 prechecks with zero failures and two existing warnings. Its early kernel queries preceded the observed v1 push. The coordinator then verified the versioned remote files cryptographically and the pushed kernel metadata and script.

## Continuation update - 2026-11-21 Stage B v1 terminal verification

- Existing `lllll188/verp-a4-dpo-stage-b/1` reached `KernelWorkerStatus.COMPLETE`. Version-specific output was downloaded to `kaggle-out/stage-b-v1`.
- `completion.json` reports `stage=dpo`, `status=passed`, `pair_gate=true`, `dpo_accepted=true`, `missing=[]`, and `checkpoint_hit=false`. `run.log` reports `EXIT dpo code=0 timed_out=False`, `STAGE dpo exit=0 accepted=True`, `RESULT status=passed sampling_exit=None dpo_exit=0 missing=0`, and `PIPELINE OK`.
- `train_summary.json` reports 75 retained train pairs across 9 tasks, 35 dev pairs, `final_margin_delta=2.8393868369715554`, `final_win_flips=23`, `accepted=true`, `peak_gib=10.622024536132812`, and `status=timebox_partial_epoch`. The accepted metrics and adapter were saved after epoch 5. Epoch 6 started but stopped at step 51/75 when the Stage B deadline approached. This is a successful accepted run, with the final epoch partial after the accepted checkpoint.
- Independent local validation recomputed all five logged SHA-256 values and matched `train_summary.json`, `diagnostics.json`, `dpo-adapter.tar.gz`, `train-pairs.jsonl`, and `dev-pairs.jsonl`. The adapter archive contains `README.md`, `adapter_config.json`, `adapter_model.safetensors`, and `train_summary.json`; archive SHA-256 is `3ccdc0151d77fd0007b4fa21970ceee6e953e1d4e611f317913188d5be988e58`.
- Fresh independent Codex Sol review verdict: Stage B v1 passed. It independently confirmed terminal status, acceptance thresholds, pair counts and source hashes, archive member byte matches, and no missing output artifacts.
- Remaining verification gaps: input SFT adapter member-level hashes were not pinned in the manifest, adapter loading was not separately tested after download, and downstream rollout performance was not run. No further GPU run or retry is authorized or needed for this accepted result.

## Continuation update - 2026-11-21 13:22 UTC - Stage B v1 passed

- `kaggle-client/bin/kaggle.exe kernels status lllll188/verp-a4-dpo-stage-b/1` returned `COMPLETE` at 13:22:36 UTC. `kaggle-client/bin/kaggle.exe kernels output lllll188/verp-a4-dpo-stage-b/1 -p kaggle-out/stage-b-v1 -o` exited 0 and downloaded 11 files, including the Kaggle and application logs.
- Completion reports `stage=dpo`, `status=passed`, `pair_gate=true`, `dpo_accepted=true`, `missing=[]`, `checkpoint_hit=false`, a 210-minute planned total. The 90-minute DPO setting reserves time in combined mode; this DPO-only process used the Stage B deadline and ran 12,339.8 seconds. The summary reports `accepted=true`, `final_margin_delta=2.8393868369715554` (threshold 0.01), `final_win_flips=23` (threshold 1), five recorded epochs and `status=timebox_partial_epoch`. The summary stop reason and successful completion describe the same run.
- Diagnostics and aligned JSONL agree: 75 train pairs across 9 tasks and 35 dev pairs across 5 disjoint tasks. The 29 dropped train candidates were duplicate truncated pairs. Both source hashes match the verified dataset package, and both aligned hashes match the summary and diagnostics.
- The 40,440,082-byte `dpo-adapter.tar.gz` opens and includes README, config, safetensors weights and the identical standalone training summary. Config and weights match the separately downloaded copies. Adapter SHA-256 is `3ccdc0151d77fd0007b4fa21970ceee6e953e1d4e611f317913188d5be988e58`.
- Both logs report `STAGE dpo exit=0 accepted=True` and `RESULT status=passed sampling_exit=None dpo_exit=0 missing=0`. All five artifact hashes in the logs match the downloads. Stage B v1 is terminal. The final independent Codex Sol review passed. It repeated the acceptance calculation, both pair hash checks, all five log hashes, the four adapter-member byte comparisons, and all eight private dataset v1 hashes.

- Independently recomputed the accepted margin delta and 23 sign flips from the 35 saved dev margins. Verified safetensors integrity for 192 tensor data ranges. The completed independent Codex Sol review on the concurrent execution thread corroborates the acceptance verdict and archive checks. v2 status still returned 404 after v1 completed.
- The interactive Kaggle Accelerator setting was not inspected. The API-submitted v1 GPU run is terminal. Separate adapter loading and downstream rollouts were outside this run's verification. The input SFT adapter member hash pin warning persists.

## 最新续接 · Stage B v1 本地下游验证（2026-11-21）

- 在 WSL 用已缓存的 Qwen3.5-2B snapshot `15852e8c16360a2fea060d615a32b45270f8a8fc`，从已校验的 SFT-183 归档重建 fp16 merged M0，再以 NF4 加载并启用核过 SHA-256 的 Stage B v1 第 5 轮 A4 适配器。PEFT 识别 96 个 LoRA 层，两臂在同一进程切换。原 SPEC 的轨迹级 A2 不足门槛记录继续独立保留。
- 对照已跑完。评测前锁定 GRPO validation 六题及配对种子：8107/20261121、4128/20261122、9316/20261123、19430/20261124、10077/20261125、14141/20261126。六题与 SFT-183、Stage A、GRPO train 和 Final-200 零重叠。真实 ShopSimulator v2.1 下 M0 严格成功 4/6、有效 Reward v3 终局 6/6、平均终局奖励 0.6583、平均 7.67 步。A2 严格成功 0/6、有效终局 0/6、平均 0 步，均在首个工具动作前为 `assistant_final`。评测器 mean final reward 为 0，六条均无原生终局，不作为负样本。双方无模拟器循环/超步终局或释放失败。
- Codebuddy Code 核对了私有 SFT 数据集最新内容与归档、成员清单及 WSL 副本。协调 Sol 另从 Kaggle 下载固定版本 `lllll188/verp-sft-183/1` 并复算，9/9 成员都与本地归档及清单一致。`/2` 文件列表请求为 404。Stage B v1 的挂载和 merge 日志缺运行时输入版本、成员哈希、基座 revision，保留这项历史限制。此次本地加载前已完成归档和成员校验。
- Stage B v1 的已保存门槛结论仍为 accepted。35 个唯一 dev 对的 margin 从 -0.1006 到 2.7388，净增加 2.8394，wins 从 4/35 到 24/35（23 个负/零转正、3 个正转非正），已完成 epoch 的训练 loss 从 0.6908 到 0.3814，峰值 allocated 10.622 GiB。偏好对存在原始轨迹复用，75 个 train 对涉及 55 条原始轨迹，35 个 dev 对涉及 32 条，单个 rejected 最多分别复用于 7 和 6 对。原日志没有 chosen/rejected 绝对 logp，正用冻结 dev 对逐侧复算。
- 本地下游给出六题单种子的方向性退化证据。当前 A2 不进入 RSI-1 新采样。先在待采用的采样后端验证合适的检查点能稳定发出工具调用、产出有效 Reward v3 终局，并复核 chosen 概率。达成后，从该 A2 用训练域新种子小跑，去除无效终局，优先选严格通过率 25%–75% 的任务。新偏好对通过原同任务、同 prompt、奖励差、唯一数、任务覆盖和对齐门禁后才从 A2 增量训练 1 epoch，ref 继续冻结为 M0。RSI-1 只有在冻结 dev margin 或 dev mean reward 至少一项不降时通过，两项都降则保留 A2。
- 产物在 `kaggle-out/stage-b-local-eval-r2/`，包括冻结 manifest、原始轨迹、comparison.json/.md、模拟器日志、SFT v1 成员实测及合并模型摘要。入口 `local-wsl/eval_stage_b.py`。本机模拟器已在 rollout 结束后停止。未提交 Kaggle GPU 作业、未跑 RSI/GRPO，交互式 Kaggle Accelerator 设置仍未核实。
- 逐侧 dev logp 复核已写入 33/35 对后停止本地长时评分，未伪造剩余两对。已写入的 33 对中 chosen 下降 33/33、rejected 下降 33/33；M0 margin 均值 -0.1029，A2 margin 均值 2.9078，逐行与 Kaggle 保存 margin 的最大绝对差分别约 0.00024 和 0.03056。该证据支持“相对 margin 上升伴随绝对 chosen logp 下降”的诊断，但不是 35 对完整统计。

## 独立验收 · Codex Sol（2026-11-21）

- [独立线程](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3A1c8b50ec-408f-41ba-bd06-01015fafa4f0%3Adelegate-task%3Ad0c045d1-6b71-4873-a25a-a037cee28053) 只读复核结论为：Stage B v1 训练门禁通过，下游 A2 明显退化，RSI-1 继续 deferred。
- 复核确认六题 M0 严格成功 4/6、有效 Reward v3 终局 6/6，A2 严格成功 0/6、有效终局 0/6。33/35 条逐侧评分已复现 margin，剩余 2/35 未验证。
- 复核确认任务隔离、Stage B pair 轨迹复用、SFT 归档 9/9 成员哈希和运行时未钉版本限制。未验证项为剩余两条逐侧 logp、SFT 归档自身的任务 ID 清单、Kaggle 交互 Accelerator、T4/vLLM 下游复现及四臂统一评测。

## 下一阶段规划 · Opus 5.5 复盘

- Stage B v1 保留已通过的数值门禁结果。当前适配器的六题 rollout 均未发出工具动作，暂停 RSI-1。
- 首个诊断复用冻结 dev 对和六题首轮上下文，先在现有环境做 teacher-forced 逐 token 评分，明确 logp 单位，分段检查工具格式、参数、EOS，并核验模板、截断、mask 和首步 token 概率。Kaggle 训练代码启用 NF4。跨后端前先对齐基座、量化计算精度及协议。
- 若发现 mask 或模板错误，先修该错误。若两侧概率下降在匹配配置下复现，再对照早期检查点、较小训练步数和 chosen NLL。事先冻结候选选取规则与 rollout 门禁，沿用原 DPO 验收口径。
- 候选模型通过实际工具调用与 Reward v3 终局检查后，再用训练域新种子采样。新增偏好对通过原门禁后启动 RSI-1。GRPO 对照暂缓至采样协议稳定。复盘仅确定路线，诊断和候选训练待执行。

## RSI-1 续接 · 逐 token 诊断完成，A2 候选训练中

- WSL 用现有 SFT-183 merged M0 和 Stage B v1 adapter 做 NF4 FP16 逐 token 实测。三份 merged M0 权重 SHA-256 校验通过。冻结 dev 35/35 对的两侧共 70 条，在线提示的 token 边界与旧 label mask 一致，全部在 8192 内。旧 mask 另外监督首个分歧前的 assistant 回合，监督前缀 token 中位数为 76。诊断输入、token logp 和汇总见 `arms/rsi1/diagnostics/`。
- 35 对 chosen 平均 logp 从 −0.2616 降到 −12.7471，rejected 从 −0.1611 降到 −15.4890，两侧各 35/35 都下降。M0 与 A2 v1 的本地 dev margin 分别为 −0.1006 和 2.7419，逐对与 Kaggle 保存值的最大差分别为 0.00024 和 0.03056。六个相同的在线首轮提示上，M0 的首 token 是工具起始符且概率超过 99%，A2 v1 的最高概率 token 是「我」，工具起始符 logp 在 −48.15 至 −41.86 nats。
- Codebuddy Code 独立核对了模板、角色、XML、mask、EOS 和截断，确认已下载产物只保留最后一个完整 epoch 的 adapter。候选保持原模板和原冻结 dev 评测，只收窄训练监督到首个分歧 assistant 回合。已冻结 `arms/rsi1/protocol.json`，包含候选顺序、chosen logp 门槛、真实 rollout 门槛和原有偏好对门槛。WSL 正在执行 `local-wsl/run_rsi_phase.sh train-candidate short-dpo`。另一个候选仅在短程 DPO 未通过门槛后执行。
- RSI 训练域预先锁定 17311、2572、16042、5533、1588 和 4595，清单及 24 个新种子已落盘，尚未开始采样。待候选训练终态后用 `local-wsl/continue_rsi.sh` 跑六题门禁、真实采样、对齐配对、整 1 epoch 和冻结配对验收。最终交接记录以 `arms/rsi1/state.json` 和 `arms/rsi1/comparison.json` 的实际落盘状态为准。
- 复查 Kaggle Stage A v7 与 Stage B v1 均为 `KernelWorkerStatus.COMPLETE`，原草稿 notebook 的版本状态 API 返回 404。当前延续未提交 Kaggle 作业。草稿界面的 Accelerator 仍未核实。

## RSI-1 续接 · A2 候选切到私有 T4

- 本机先完成了 75 train 和 35 dev 的冻结 M0 参考分数。首个 backward 在 `save_on_cpu(pin_memory=True)` 的分配处返回 `torch.AcceleratorError: CUDA error: out of memory`，零优化器步。两个普通内存暂存方案分别在 7040/6943 token 样本反向预检运行约三分钟后结束，退出 143，均无权重更新。FLA 0.6.0 试验在冻结 M0 前向的 SDPA 路径报 `RuntimeError: CUDA driver error: device not ready`，退出 1。日志留在 `arms/rsi1/short-dpo-r1.log`、`short-dpo-r2.log`、`short-dpo-fla.log`。
- 构建私有 Kaggle 输入 `lllll188/verp-rsi-candidate-inputs/1`。上传归档 SHA-256 为 `98be1f0a0fdb4c814d80aa63825ef0595556458940fb405462eb53190f40a8df`。Kaggle 展开归档，重新下载后逐个验证 50 个文件的 SHA-256。候选 kernel `lllll188/verp-rsi-candidate/1` 已按 `NvidiaTeslaT4`、服务端 14400 秒、脚本 210 分钟提交。监控记录在 `kaggle-out/rsi-candidate-package/worker-status.log`。
- 成功条件仍由 `arms/rsi1/protocol.json` 固定。终态后下载 candidate v1 的训练摘要及 checkpoint，再按候选顺序做本机六题实测。采样、配对、增量和最终验收仍待执行。
- 在旧 Kaggle 草稿编辑器确认 Draft Session 为 off。将旧草稿的 Accelerator 由 GPU T4 x2 切为 None，回读看到 None 已勾选、Draft saved、Draft Session 仍 off。证据见 `arms/rsi1/kaggle-draft-accelerator.json`。

## RSI-1 续接 · 本机 FP16 反向预检通过并启动候选

- 原 FP32 准备路径在 FLA 上重测单对参考前向，结果与原 Torch 路径最大差约 0.00011 nats/token，耗时约 101 秒。首次预检脚本在前向后引用了尚未赋值的 `chosen_nll`，已修正赋值顺序。普通 FP32 路径的反向复测耗时过长，进程已结束。相关进程均执行零优化器步。
- 保留冻结基座的 FP16 dtype、LoRA 仍可训练、FLA 0.6.0、关闭 WSL expandable segments 后，最长 7040/6943 token 对的两个参考前向约 26.3 秒，带反向的预检约 50.3 秒，峰值 allocated 3.69 GiB，LoRA 梯度范数 0.204。两侧 M0 logp 与原路径最大差 0.00029 nats/token。预检只测梯度，`runtime-probe-fp16/runtime-probe.json` 记录零优化器步。
- Kaggle v1 持续排队约 42 分钟。通过该作业的 Active Events 停止排队，在 17:17:51 UTC 用固定版本 API 确认 `KernelWorkerStatus.CANCEL_ACKNOWLEDGED`，之后才启动本机候选。旧草稿仍 off，Accelerator 为 None。
- 本机实际训练目录 `arms/rsi1/short-dpo-local-fp16`，日志 `arms/rsi1/short-dpo-local-fp16.log`。训练参考用同一冻结 M0 和训练内核重算，检查点离线评测还原到原 Torch 及 k-bit 准备精度。训练仍在执行，之后按原门禁做真实 rollout、采样和增量。

## RSI-1 续接 · 短程 DPO 两轮均未过门槛，chosen NLL 候选执行中

- 短程第 1 轮完成 75 步，loss 0.68759，冻结 dev margin Δ−0.00321，chosen Δ−0.03107。第 2 轮原进程在 dev 评分切回训练后首步耗时约 220 秒，后续同样变慢。保留完整第 1 轮的 adapter 和日志，停止该进程，退出 143。
- 以完整第 1 轮 adapter 在新进程接续，AdamW 状态重新初始化。同一数据、随机顺序、冻结 M0 和纯 DPO 目标，完成第 2 轮 75 步。首步 loss 与原进程已记录的首步一致。完整第 2 轮 loss 0.66531，冻结 dev margin Δ+0.02889，chosen 平均 logp Δ−0.13747 nats/token，超出预定 −0.10 下限。两轮均未入选，产物在 `arms/rsi1/short-dpo-local-fp16/epoch-1/`、`arms/rsi1/short-dpo-local-restart/epoch-2/`。
- 已启动冻结计划中的 `anchored-dpo`，加入 0.1 × chosen NLL，从 M0 重新训练。继续使用同一冻结参考评分、任务与指标。当前驱动为 `local-wsl/continue_rsi.sh short-dpo-local-restart`，候选日志位于 `arms/rsi1/anchored-dpo.log`。

## RSI-1 续接 · 合格 A2 已选定，真实训练域采样中

- `anchored-dpo/epoch-1` 完成 75 步并通过全部离线门槛。原冻结 35 对的 mean margin 由 −0.100568 变成 −0.075117，增加 0.025451，wins 由 4 增至 5，chosen 平均 logp 增加 0.010070 nats/token。总训练 loss 由起点 0.723782 降到 0.717341，峰值 allocated 6.29 GiB。训练进程在第 1 轮盘点后多进入第 2 轮 10 步，随后停止，未将这些权重纳入任何验收或采样。
- 该完整第 1 轮 adapter 在相同六题、相同种子、真实 ShopSimulator v2.1 上 6/6 执行首个工具、6/6 有效 Reward v3、3/6 严格成功，平均终局奖励 0.364236，平均 7.67 步。无环境或释放错误。归档 SHA-256 为 `600bd4180a849b97eb7a9f3227985cfc8cd33cc412ea916079bb8de23d1cf2e1`。
- 入选记录 `arms/rsi1/selected-a2.json`。已从该 A2 启动预先冻结的 24 条训练域新种子采样，报告和轨迹写到 `arms/rsi1/sampling/`。本轮待完成步骤为新增配对门禁、增量整 1 epoch 和冻结评测。
- 首批 24 条已全部落盘，19 条有效 Reward v3 终局，5 条按规则剔除。首轮对齐保留 7 个唯一新对，覆盖 2572、5533、16042，达到任务覆盖但差一对。按冻结协议已开始唯一一次扩 K，每题追加四个新种子。见 `arms/rsi1/pairs-initial/pairs_diagnostics.json` 和 `arms/rsi1/sampling-extension/`。

## RSI-1 续接 · 新偏好对通过门槛，增量正在训练

- 48 个不同的新种子共得到 48 条真实轨迹，其中 42 条有原生有效 Reward v3。生成于同一合格 A2，任务、种子、模型 SHA、模拟器及生成参数见两份 sampling manifest。
- 对齐后保留 27 个唯一新对，三项任务严格通过统计分别是 2572 的 5/7 条有效终局、5533 的 6/8、16042 的 4/6，贡献 10、12、5 个新对。其余任务 1588 为 4/5、4595 为 8/8、17311 为 8/8。按边界优先选择剔除了 1588 的 3 对。未将 6 条无效轨迹用于配对。
- 新对加入原 75 对，偏好池共 102 对，SHA-256 `5e14bc20f44f5cf53d1eb69f8e94a4745ada77fc84089a56159f5ff9a37e0d14`，冻结 dev 仍为原 35 对。详情 `arms/rsi1/pairs-final/pairs_diagnostics.json`。
- 已启动 `arms/rsi1/increment/` 的整 1 epoch，策略从所选 A2 加载，冻结参考为 adapter 关闭时的同一 M0。冻结配对基线按候选 adapter/input SHA 匹配读取，增量训练参考仍针对合并后的 102 对重新计算。正在运行，最终六题验收待执行。

## RSI-1 完成 · 冻结 dev margin 通过，六题奖励下降

- 合并池 102 对全部完成一次优化器更新，共整 1 epoch。策略从所选的 A2 adapter 加载，参考为当前策略 adapter 禁用时的冻结 SFT-183 merged M0。基座权重与摘要内 SHA 一致，汇总中确认冻结参数版本保持不变。优化器逐步日志、全部冻结 M0 参考及 35 对逐侧评分在 `arms/rsi1/increment/`。训练加 dev 评分用时约 14.7 分钟，峰值 allocated 6.29 GiB。
- 35 对冻结 dev 的 mean margin 从 −0.075117 升到 +0.001583（Δ+0.076701），胜对从 5/35 升至 17/35。chosen 平均 logp 下降 0.19894 nats/token。六题同种子真实评测中，首工具执行均为 6/6，原生有效 Reward v3 终局从 6/6 到 5/6，严格成功从 3/6 到 1/6，mean final reward 从 0.364236 到 0.047830（Δ−0.316406）。A2r 通过预定的「至少一项不降」验收，六题结果显示购物效果下降。
- A2 归档 SHA-256 为 `600bd4180a849b97eb7a9f3227985cfc8cd33cc412ea916079bb8de23d1cf2e1`，A2r 为 `9dd2e7919a7403271da9b3017817b6fc973be95e7d643eb339378edd08e055bf`。两归档成员及内附摘要已逐一重算。报告、复现、原始轨迹、数据与模型摘要见 `arms/rsi1/`。
- 以两批原轨迹在临时目录重新生成偏好池。合并池、两份新增对 JSONL 和配对摘要四份文件均与交付件逐字节相同。旧 Stage B 预检另跑 65 项，0 失败。
- 模拟器日志分别记录 6、24、24、6 次释放，与候选评测、两批采样和 A2r 评测的轨迹数一致。Safetensors 读取确认 A2 与 A2r 各有 192 个秩 16 的 LoRA 张量。新进程重载 A2r 后复算 35 个冻结 dev 对，chosen、rejected 和 margin 与训练摘要逐项完全一致。
- 本机训练与模拟器均已退出。Kaggle 候选 v1 排队约 42 分钟后撤回，API 确认为 `CANCEL_ACKNOWLEDGED`。旧草稿确认 off 且 Accelerator=None。Final-200 只取任务 ID 核验隔离，GRPO 未启动。
- [Codebuddy Code](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3A634432a6-cab1-4f57-9e8c-ce233ef6461a%3Adelegate-task%3A64680beb-2dc6-44cf-a224-5c6d237c10fd) 独立核对原模板、冻结评分、旧监督范围和 checkpoint 保留情况。候选采用其指出的分歧轮 mask 修正，冻结评测保持原样。
- [Codex Sol 独立终验](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3A634432a6-cab1-4f57-9e8c-ce233ef6461a%3Adelegate-task%3A21fde6b4-6e5f-474e-b6bc-389e8acd4047) 复核 48 个种子、数据隔离、两份归档、27 个新对（最小奖励差 0.95625，最长 4718 token）、102 个独立步以及两项冻结 dev 指标。计算结论为通过预定 OR 门槛，真实六题退化。复核指出的状态与两项校验和更新时序已修正，以本条、`arms/rsi1/state.json` 和同目录重封的 `SHA256SUMS` 为准。上方运行中条目为阶段历史。

## RSI 后续 · 锚定增量改善 A2，M0 仍为六题最优（2026-11-22）

- 先做静态 mask、首工具和实际 teacher-forced 审计。A2 到 A2r 的首动作平均 logp 由 −0.109092 降到 −0.183268，变化主要体现在查询值。本机首工具执行均为 6/6，四题更换首搜参数，后续观察约束拦截从 2 次增至 7 次。102 对中有 32 对的监督区间前 token 前缀不同。初稿把 27 对新增池和 102 对合并池混淆，已按独立复核修正。
- 从 A2 用原 102 对、冻结 M0 参考、相同学习率/β、随机顺序和 mask 跑一整轮，只恢复既有 0.1 × chosen NLL。离线 margin 增加 0.008392，chosen logp 下降 0.037832 nats/token。固定六题上，严格成功 3/6，有效终局 6/6，首工具 6/6，平均步数 8.33，平均奖励 0.441667（A2 为 0.364236）。该候选通过预先确定的相对 A2 推进条件。档案 SHA-256 为 `093aced59cba6dddea5423c2cde567d9af431d33448aed6f04bd9e2e2436bda8`。
- 从 M0 训练固定过滤的 45 个共享前缀对，覆盖九个训练任务。相对 M0，离线 margin 增加 0.014336，chosen logp 增加 0.009061 nats/token，原 A2 离线门槛通过。六题严格成功 2/6，有效终局及首工具均 6/6，平均步数 6.17，平均奖励 0.055903，未超过 A2。档案 SHA-256 为 `9f6a569f7b6685145a1169819aacce5f702b676779e87911b121b49ffe3db02a`。
- 已实测的购物首选仍为 SFT-183 M0，4/6 严格成功，6/6 有效终局及首工具，平均奖励 0.658333，平均 7.67 步。保留锚定增量为本轮最好的偏好优化候选。Reward v3、六题及种子、生成参数、冻结 dev masks 和原有门槛保持原定义。Final-200 仅作 ID 隔离核对，GRPO 未启动。
- 同口径 GRPO 交付验证仍有明确运行资产缺口。上游 step 100 报告使用 200 题、温度 0，strict 62.0%、mean reward 0.5158。当前唯一 GPU 为 6 GiB RTX 3060，固定配置给 vLLM 的 0.45 显存约 2.70 GiB，低于本地同架构 FP16 权重约 4.12 GiB，现有运行环境没有 veRL、vLLM 或 Ray。对上游 GitHub releases 和 Hugging Face 项目名检索均返回 HTTP 200 和空列表。未取得可直接复用的上游 step 100 checkpoint。
- 本机完成两轮共 147 个正式优化器步，六题候选评测各 6 题，训练和模拟器均退出。两轮 GPU 利用率采样峰值为 100%，PyTorch 峰值 allocated 约 6.29 GiB。完整日志、硬件样本、数据/模型/模拟器哈希和复跑入口见 [新臂对照](arms/rsi2-diagnostics/comparison.md) 和 [复现命令](arms/rsi2-diagnostics/REPRODUCE.md)。
- [Codebuddy Code 独立只读审计](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3A791de97a-fb85-4c77-85ab-e1e3fd139e9b%3Adelegate-task%3A69a49465-6939-483f-8823-0893f0016aa7) 核对了新增首搜监督、样本复用、LoRA 变化和终局合法性。[Codex Sol 独立终验](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3A791de97a-fb85-4c77-85ab-e1e3fd139e9b%3Adelegate-task%3A23e8edb5-02ab-4197-962c-5c00a12b8804) 复算并确认 102/45 步、两份归档及实际加载权重、三片 M0 权重、两项模拟器哈希、固定评测与逐题指标。两次评测均有六次释放且无错误。验收通过，M0 保持购物首选，GRPO 同口径水平未核实。另用新进程重跑六个 teacher-forced 样本，逐 token 评分完全一致。

## 续接检查点 · 正在执行 G1 和确定性开发集选模（2026-11-22）

- 本轮为 T3。训练、评测和私有 Kaggle 作业跨阶段，优化脚本和证据落在 `arms/grpo/`，根交接由协调者负责。上游检出保持原样。临时远端修复和私有运行版本可以单独停用。
- Kaggle `lllll188/verp-grpo-runtime/1` 已完成。实际枚举到两张 Tesla T4，固定上游 setup 成功安装 veRL 0.8.0、vLLM 0.25.1 和固定 Transformers 提交，真实挂载 SFT-183。输出在 `arms/grpo/kaggle-runtime-v1/`。`verp-grpo-runtime/2` 尝试原入口及临时 launcher/manifest 修复，并在另一张卡上评估 M0。
- 本机 `arms/grpo/g1-local-v2` 正采样和优化。已验证两步真实优化器更新，`K=4`，SFT-183 M0 指纹与实际 A2 参考模型完全一致。九个训练任务从 A2 实际对齐后的任务列取，采样维持 0.7、top_p 1.0、512 token、30 步及 Reward v3。最小实现使用组内标准化奖励、PPO clip 和 assistant 工具动作掩码。首个组有效奖励全相同，按零组内信号跳过。旧 `g1-local-v1` 在启动模拟器前因解析 venv 链接丢失 Flask，已修复并重启，未产生 rollout。
- 私有 `verp-grpo-dev-selection/1` 发现 Kaggle 自动展开 ZIP。API 文件清单确认实际布局后，`/2` 从展开路径按 SHA 验证资源并提交。`arms/grpo/dev-selection-protocol.json` 预先锁定 16 个与六题不同的 GRPO validation 样本、候选集合、温度 0 及选择规则。额外继续 SFT 只取与已有 183 条训练集、开发集和两套 200 题均不重叠的上游教师轨迹。
- 上游公开 step 100 为 124/200 严格成功及 0.515842000534188 平均奖励。其确切旧集 SHA-256 为 `2c4ff070e13ddc30796d38e85170210e7d3c211992425a62090f2419fe8e0208`。HEAD 的 Final-200 Clean 为 `d99112a20ef47534c27a32e4b38229bf048dcc6b06fef2e3e919aac3093662f5`，与旧集共享 119 个 ID。`arms/grpo/benchmark-identity.json` 核实与实际训练及已有开发任务零重叠。当前计划用原报告的 200 题和报告期代码对选定策略仅运行一次，分开报两项目标。报告基线来自公开记录，权重未取得。两套 200 题均只核对了 ID 和哈希，截至本检查点无盲测启动、选模或逐题结果分析。
- 互补审计由 [Codebuddy Code — 核验上游评测协议与盲测资产](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3A9720bf09-520e-4e08-a159-3a7c2f79a125%3Adelegate-task%3A21dc86ef-a376-43a5-9b64-c1e283eaf07a) 完成。实施完成后再交给独立 Sol 审核固定证据。运行状态和下一步见 `arms/grpo/state.json`。

### 检查点更新 · G1 优化和固定六题已完成

- G1 实测 6 步、36 条训练轨迹、35 条有效 Reward v3 终局，训练与采样 33.06 GPU 分钟，峰值 allocated 4.35 GiB。九个任务全部采过 4 条，三个有效批次各优化两步，一个全零方差批次跳过。六个更新的 PPO clip fraction 均为零。第 6 步适配器散列 `60e7967954dc66e77abdd44c998eb7c19ab04e9c261e8c8b2bc7e6f94b3a3a00`，档案 `arms/grpo/g1-adapter.tar.gz`。
- G1 六题严格成功 3/6、有效终局 6/6、平均奖励 0.460764；M0 4/6、6/6、0.658333。四臂逐题证据已经生成，G1 的固定 35 对评分补跑正在进行。`verp-grpo-g1-dev/1` 已提交同一个温度 0 的 16 题面板。
- 上游原 launcher 在 Kaggle 同样出现 `NameError: name 'overrides' is not defined`。临时修正参数及环境清单的过期哈希后通过固定依赖预检，随后 Ray 触及 30 GiB 主机内存的 95% 配额，停止于初始化。尝试详情、官方排障链接和失败日志在 `arms/grpo/kaggle-runtime-v2/`。上游未产出任何优化步，正式 G1 来自同 harness 重实现。[Ray 内存预防文档](https://docs.ray.io/en/latest/ray-core/scheduling/ray-oom-prevention.html)
- 同一 Kaggle 作业的 M0 确定性开发评测已完成，6/16 严格成功、14/16 有效终局、平均奖励 0.270062。`verp-grpo-runtime/2` 完成后已读取 CPU-only 保存版本 `/3`，GPU/TPU 均关闭，`machine_shape=None`。其他候选开发作业仍在运行，最终盲测尚未启动。

### 检查点更新 · 七个候选评完，A2r 已冻结

- 固定 35 对已在同一 NF4/FP16 FLA 路径上完成四臂评分。G1 margin −0.100452、4/35，M0 −0.100661、4/35。旧 Torch 补跑在 M0 仅处理 10 对后因速度停止，保留日志。四臂表、逐题结果及开销在 `comparison.md`、`comparison.json`。原有历史门槛分数保持可追溯。
- 七个策略在温度 0、35 步的固定开发面板上各完成 16 题。A2r 7/16 严格成功、15/16 有效终局、平均奖励 0.292778。M0 与 G1 均 6/16、14/16、0.270062。半幅锚定增量取得 0.378330 平均奖励，有效终局 13/16，未过预先冻结的 14/16 门槛。新增继续 SFT 真实完成 96 个更新，6/16 严格成功、平均奖励 0.250921。
- 2026-11-22 06:04:50 UTC 已按原选模规则冻结 A2r，回执 SHA-256 `9598c51dfafa6e04af00b1ef8e656a6b329040c49c7dd86cf120f52173cb21fe`。`verp-grpo-final-blind/1` 已提交，先用 2 个固定 dev ID 验证所选模型、历史评测器和双 T4。最终提交只允许一轮旧 Final-200 的温度 0 评测，产出汇总和 SHA。当前 Final-200 Clean 仍只核对 ID 和哈希。
- `verp-grpo-dev-selection/2` 与 `verp-grpo-g1-dev/2` 已结束，均读取 `/3` 配置确认 GPU/TPU 关闭及 `machine_shape=None`。本机模拟器端口已释放。最终作业的远端状态查 `lllll188/verp-grpo-final-blind`，先查 `/1` 是否已写 `blind-started.json`，避免重复启动。

### 检查点更新 · 历史模拟器修复后重新做盲测前置验证

- `/1` 已完成双 T4 加载，与锁定 A2r 合并权重的 SHA 全部一致。在历史运行时两道开发题点击商品详情时复现 `NameError: name 'selected_option' is not defined`，在写入 `blind-started.json` 之前退出。Kaggle API 对 `/1` 的最终文件清单确认无启动回执和聚合结果，历史 200 题没有开始。
- 私有最终包 v2 只更新历史运行时的 HTML 渲染修复。在报告期模拟器应用上游 `d99a0acae38bd5ef6bd1768a5c12bf629a2690ed` 的单行改动，新旧文件 SHA 均匹配该提交序列，Reward v3、任务集、保存权重与评测聚合代码沿用冻结记录。`/2` 是同一冻结策略第一次实际盲测的候选执行。先验步骤仍以开发题进行。[修复提交](https://github.com/YYHDBL/shopping-grpo-longhorizon/commit/d99a0acae38bd5ef6bd1768a5c12bf629a2690ed)

- 独立 Sol 复算原 G1、四臂、七候选和选模，并发现 G1 v2 的采样默认 `top_k=50` 与 PPO 全词表概率不一致。原数据继续保留并给出限制。本机已提交 `g1-local-v3-topk0`，训练显式关闭 top-k，统一六题恢复冻结的 top-k。该补跑独立于已冻结的 A2r 和 Final-200。[独立验收](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3A9720bf09-520e-4e08-a159-3a7c2f79a125%3Adelegate-task%3Ac6e7455d-8c02-46f5-b5ce-60f510584983)

### 检查点更新 · G1 整改完成，盲测已启动

- `g1-local-v3-topk0` 真实完成 36 条 rollout、35 条有效 Reward v3、9 组、6 个优化器步。训练和采样 29.76 GPU 分钟，峰值 allocated 4.35 GiB。补跑的 G1 六题为 4/6、6/6 有效终局、0.658333 平均奖励，与 M0 持平。相同 35 对 FLA 评分 G1 margin −0.100390、4/35。新档案 SHA-256 `f8db261573c2e894bdf3220c3cbcf3a0427a0879c63a8ec293f257d03bcb8400`。统一对照已更新到 v3，开发选模回执仍引用当时的 G1 v2 指纹和结果。
- Kaggle `verp-grpo-final-blind/2` 已通过历史运行时的两道开发题预检，于北京时间约 16:03 进入 `blind-progress`。只跟踪作业状态和完成计数，最终只下载固定聚合、启动回执、模型与运行时指纹。当前仍无聚合结果。仓库外的完整上游 step100 权重未取得，上游 62% 和 0.515842 为公开归档值。

### 最终结果 · 200 题盲测完成，两项指标均未达到上游基准

- 冻结策略 A2r 在报告期原始 200 题上实测严格成功 **98/200（49.0%）**、平均终局奖励 **0.353787**。两项分别低于公开归档的 124/200（62.0%）和 0.515842，差距为 13.0 个百分点和 0.162055 奖励。聚合 SHA-256 `d6106c72e7435027c63db08b914189fd135d2f8148f3ffac031d4b380cd42f32`。[对照](comparison.md) · [聚合](arms/grpo/kaggle-final-v2/blind-aggregate.json) · [冻结模型](arms/rsi1/increment/epoch-1/adapter.tar.gz)
- `/2` 使用报告期评测和汇总代码、同一任务清单和商品池、Reward v3、温度 0、top_p 1、35 步上限、每轮 512 token。历史模拟器带上游的单行商品页修复，本次 vLLM FP16 双 T4 并发运行。报告期上游 checkpoint 未独立重跑，公开训练和部分服务细节不具备逐字节复跑证据。
- 共 200 个唯一任务、每题一次、0 个基础设施错误。`/1` 在开发题前置验证退出，`/2` 是唯一的历史 200 题盲测。只下载聚合及哈希回执，测试结果未用于选模、调参或失败分析。当前 Final-200 Clean 与历史集共享 119 个 ID，两个集合均通过实际训练与开发 ID 隔离核验。Clean 未运行。
- Kaggle 最终 worker `/2` 完成后已保存并回读无运行 `/3`，GPU 和 TPU 均关闭、`machine_shape=None`。同样回读确认三个开发/运行 worker 为 `Accelerator=None`。本机训练、评分及模拟器已停止。[最终收尾证明](arms/grpo/kaggle-final-accelerator.json)
- 交付包括整改后 G1 和四臂报告、七候选开发结果、最终冻结 A2r、两项聚合指标、复现命令和证据归档。上游 veRL 优化仍受主机内存限制，上游 rollout fixture 和 GRPO reward adapter 测试的失败原样保留。新 Sol 独立复验通过整改、冻结模型、盲测聚合和资源回收，报告已根据其意见更正 G1 证据引用与阶段门禁摘要。后续优化须用新开发证据，与本次已消耗历史测试集隔离。[独立复验](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3A9720bf09-520e-4e08-a159-3a7c2f79a125%3Adelegate-task%3A50fb2d95-715e-4a80-a48f-a555528e3f4f)

## 新会话交接 · 2026-11-22 16:49 CST

- 当前 Kaggle 最终盲测 kernel `lllll188/verp-grpo-final-blind/2` 状态为 `RUNNING`。不要重复提交。终态后仅下载固定聚合、启动回执、模型与运行时指纹，核验温度 0、历史 Final-200 口径和 SHA-256。
- 当前锁定候选为 A2r，选模回执 SHA-256 为 `9598c51dfafa6e04af00b1ef8e656a6b329040c49c7dd86cf120f52173cb21fe`。本机 G1 v3 top-k=0 补跑已完成，六题为 4/6 严格成功、6/6 有效终局、平均奖励 0.658333，与 M0 持平，但不改变已冻结 A2r 的最终盲测选择。
- 已知历史问题：盲测运行时曾有 `selected_option` NameError，已用上游提交 `d99a0acae38bd5ef6bd1768a5c12bf629a2690ed` 的单行修复生成包 v2，并通过两道开发题预检。上游公开 step100 指标为 200 题、温度 0、strict 62%、mean reward 0.515842，完整权重未取得。
- 新会话第一步：查询同一 kernel 状态，若终态则下载 `/2` 输出并验收，不重复提交。随后更新本文件并对照上游口径报告实测结果。当前无须重新跑 RSI 或 GRPO 训练。

## Continuation update - 2026-11-22 final blind terminal verification

- Queried only the existing Kaggle kernel `lllll188/verp-grpo-final-blind/2`; status was `KernelWorkerStatus.COMPLETE`. No submission or rerun was issued.
- Downloaded versioned output to `arms/grpo/kaggle-final-v2/output-v2/` with `kaggle kernels output .../2 -o`. Download exited 0 and included the fixed aggregate, startup receipt, model fingerprint, runtime fingerprint, final-kit hashes, progress, GPU, merge, and provenance logs.
- Receipt verification passed with `python arms/grpo/verify_final_receipt.py arms/grpo/kaggle-final-v2/output-v2`. It checked the frozen A2r selection, freeze and benchmark SHA-256, 200 unique one-shot tasks, temperature 0 / top_p 1, context window 24576, no compaction, max steps 35, 512 generated tokens per turn, evaluator commit `8979f22be2674c2a2829347457a6325022b85919`, Reward v3, and the historical renderer fix commit.
- Blind aggregate: 200/200 completed attempts, strict successes 98, strict success rate 0.49, total reward 70.7574433379121, mean final reward 0.3537872166895605, done tasks 187, reward-valid tasks 184, purchase successes 99, mean steps 7.805, infrastructure errors 0, elapsed 2777.32443641 seconds. The receipt records benchmark SHA-256 `2c4ff070e13ddc30796d38e85170210e7d3c211992425a62090f2419fe8e0208`, temperature 0, top_p 1, one rollout per task, and private trajectories SHA-256 `944e19d40d41cb0e2e1c7efa8af0521c8c760ae3b12086cbfe5ac01e7b0a2cfc`.
- Startup receipt `blind-started.json` records model `a2r`, freeze SHA-256 `9598c51dfafa6e04af00b1ef8e656a6b329040c49c7dd86cf120f52173cb21fe`, benchmark SHA-256 above, 200 expected tasks, one rollout per task, and temperature 0.
- Model fingerprint `a2r-model.json` records adapter SHA-256 `5c5f7d4ef0a7fc399308f1d802e79a59c6c94fbbbcf87cf6f78b0badcd6f11ea`, adapter config SHA-256 `5b3cb62b2c584f02c400fd7630ed8a1500ccc145bc6905cf028dd786efe86bf1`, and merged model shard hashes. Runtime fingerprint `historical-runtime.json` records archive commit `8979f22be2674c2a2829347457a6325022b85919`, simulator commit `9ecba272963960ab4a10e1a781bd05cd7634ce20`, product SHA-256 `57b10950a0064d16c81535a1d764a75879a508d250dde8a2a1787c5e6045559f`, index SHA-256 `a53b9017798bb7c4e9ef53c9a83b2613484fef8ee9f4834f9059b26d7cc4f657`, Reward v3, and evaluator/source fingerprints. GPU log reports two Tesla T4 15360 MiB devices with driver 580.178.04.
- Against the report-era upstream baseline of strict 0.62 and mean reward 0.515842000534188, the blind result is -13.0 percentage points strict and -0.16205478384462757 mean reward. Both acceptance flags are false.

## Continuation update - 2026-11-22 step-level branch audit

- Existing Kaggle workers were queried before any new submission. The final blind receipt remains the only historical 200-task run, with 98/200 strict success and no infrastructure errors. No blind trajectories were opened.
- Read-only task inventory audit found 23,421 simulator goals and 20,985 IDs not present in the recorded local training, development, or evaluation artifacts. This is a local-record isolation result. Unavailable remote outputs and task feasibility were not claimed as exhaustively proven.
- This session reprocessed the existing Stage A v7 real anchored branch rollouts from frozen M0 and Reward v3. It produced 45 unique training pairs over 9 tasks and 14 unique dev pairs over 5 tasks. Training reward gap min/median/max was 0.95625/1.0135416666666666/1.85. The mask retained 4,912 labeled tokens in divergence turns and masked 342,386 context tokens. Maximum example length was 4,438 tokens. Source SHA-256 is `4c0cd0a015cdda8fe79a9c560985ff058660f2d2de9c21fac48f0a99e60b2504`.
- The reproducible pair builder is `arms/step-rloo/build_pairs.py`. It requires Reward v3 validity, matched encoded context and observation, later tool divergence, deduplicated encodings, and divergence-turn labels. The selected dataset is `arms/step-rloo/v7-step-pairs-r3/`.
- Fresh unanchored M0 produced 8/8 valid Reward v3 terminals over four development IDs. Both reward-discriminating comparisons differed in the first search, leaving zero eligible later-action pairs. The corresponding v6 count on the same IDs is 29/30. The anchored expansion was interrupted after 6/40 to prioritize the independent unanchored check and avoid competing GPU work. Its partial output is retained separately. Neither fresh sample enters the DPO pool.
- A 200-ID holdout lock was written before model selection. The deterministic inventory excluded 2,517 recorded IDs and left 20,904 eligible goals. The new manifest ID SHA-256 is `ff99c91dd7a95bc89bb1e7699a105f52596be8e03085eb8bc98af228a4f0515d`. No evaluation started on the new IDs. See `arms/step-rloo/new-holdout-v2/` for the exclusion fingerprint and source list.
- DPO on the fixed v7 later-action pool completed one epoch (45 optimizer steps) in `arms/step-rloo/dpo-r2-fla/` with FLA 0.6.0 and FP16 frozen weights. Frozen 14-pair dev mean margin improved by 0.033569, wins 4→6, chosen log-prob declined by 0.021346 nats/token, and mean train loss was 0.689932. Peak allocated memory was 3.688 GiB, and elapsed time was 498.63 s. Selection and adapter archive were rehashed and the 45 steps recomputed. The earlier PyTorch fallback completed frozen reference scoring and was stopped before an optimizer step.
- The selected DPO checkpoint failed the paired six-task simulator gate in `arms/step-rloo/online-r1/`. M0 had 4/6 strict successes and mean final reward 0.658333. DPO had 2/6 and 0.166667. Both arms completed six valid Reward v3 terminals. The accepted pair-margin result and the rejected live candidate are archived at their fixed hashes. M0 remains the selected development policy. No GRPO-lite optimization, RSI resampling, format anchoring, or new blind evaluation was started.
- Reconfirmed historical attribution against the original summaries. Anchored A2 used 75 pairs and 75 optimizer steps. A2r added 27 pairs over three tasks and made 102 updates on the combined pool. Its 35-pair margin delta was +0.076701 and its six-task mean reward delta was −0.316406. Historical G1 v3 retains the top-k=0 correction and was not retrained. The 98/200 historical evaluation and Clean's 119-ID overlap remain documented above.
- Zero-update sampler probe on an existing dev task compared actual processed sampling logits (temperature 0.7, top-k 0, top-p 1) with teacher-forced scores for all 164 captured tokens across eight assistant turns. Mean and maximum absolute log-prob errors were 0.000353 and 0.015974, within both frozen tolerances. This is a one-task inference check. No PPO optimizer update ran.
- WSL returned no CUDA compute processes and no listeners on 5700/8003 at end. Kaggle explicit versions Stage A /7, Stage B /1, and historical Final-200 /2 remained COMPLETE. The existing accelerator-off receipt is preserved. This continuation made no remote submission.

## 2026-11-22 三线独立对照 · 运行检查点

- 唯一协调者 `verp-abc-sol`。T3 原始判档 `--files 6 --cross-module --product`，扩展范围仍触发跨模块 T3。新输出统一在 `arms/abc-round/`，保留旧 `step-rloo` 证据。固定协议 SHA-256 `ae475857035e81ff60684136b9ffb29eef79e335767a519753d8cef380be86a5`。旧配对开发 ID 属于上游 GRPO 训练集合，冻结检查已拒绝这些 ID。新配对开发 ID、正式开发面板、训练任务和新盲测锁已核对隔离。
- A 实跑 12 题，严格成功 9/12，有效 Reward v3 终局 12/12，平均奖励 0.72560764，旧六题回归 4/6、6/6、0.65833333。111 次模拟器 API 调用，独占本机 GPU 的进程墙钟 421.84 秒。参见 `arms/abc-round/a/receipt.json`。
- C 已在 A 释放本机 RTX 3060 后启动，使用同一 SFT-183 M0 和冻结开发面板。输出 `arms/abc-round/c/` 与 `c.log`。续接时先确认当前进程和训练回执，原目录不可重复运行。
- B 采样器由原 Codebuddy 线程执行。协调者转向消息中断其首轮，临时接手 Sol 已停止，此后原 Codebuddy 在线程内续跑并恢复 B 文件的独占写入。B 使用新采样锚点，初段最多 576 次 API 调用，RSI 预留 192 次。C 同样上限 768 次。B 与 C 共用 GPU 写锁，准备与 A 实跑重叠。
- Kaggle 已有 Stage A /7、Stage B /1、历史盲测 /2 状态回读 COMPLETE。本轮无 Kaggle 提交。新 200 ID 锁 `ff99c91dd7a95bc89bb1e7699a105f52596be8e03085eb8bc98af228a4f0515d` 已重新校验，仍未使用。
## 2026-11-22 三线对照进度与首轮实测

- 最初 T3 判档为 `--files 6 --cross-module --product`，执行范围扩展到至少 13 文件后仍为跨模块 T3。保留已冻结产物哈希；B 代码文件独立所有权归 Codebuddy，协调者所有权包括 `common.py`、`c_rloo.py`、`run_b.sh`、评估、报告与 STATUS。
- 固定协议 `arms/abc-round/protocol.json` SHA-256 `ae475857035e81ff60684136b9ffb29eef79e335767a519753d8cef380be86a5`。包含 SFT-183 M0 权重与模拟器索引、配置哈希，六个训练 ID、四个偏好开发 ID、12 个在线评估 ID 和原有 holdout 的排除检查。原配对开发 ID 与 GRPO 训练集重叠，冻结器因此保留拒绝记录并改抽独立开发 ID。新 200 ID 清单 SHA-256 为 `ff99c91dd7a95bc89bb1e7699a105f52596be8e03085eb8bc98af228a4f0515d`，未运行。
- A 已完成。12/12 个原生 Reward v3 终局，9/12 严格成功，平均终局奖励 0.72560764。旧六题为 4/6、平均奖励 0.65833333。111 次模拟器调用，单独 A 流程耗时 421.84 秒，CUDA peak allocated 为 3.96 GB。
- C 已完成。M0 直接 RLOO 从冻结权重开始，共采 24 条 rollout，6 个训练组仅 2 组奖励有差异，执行 2 个真实优化器步。优化前后权重哈希不同；1,238 个助手动作 token 经过梯度路径 logp 校验，最大单步平均误差为 0.000257 / 0.000133，最大误差 0.021481 / 0.020352，低于冻结阈值。仅 236 次训练模拟器调用。开发结果与 A 一致，12/12 有效终局、9/12 成功、奖励均值 0.72560764，旧六题也保持基线。训练用时 1,493.72 秒，含开发和加载的 GPU 进程总用时 1,955.55 秒，peak allocated 4.57 GB。C 候选通过保留门槛但没有测得开发收益，且仅两步及两个有差异任务，方向性证据很弱。
- B 采集器 CPU 检查 25 项通过，并复核了冻结 ID、同索引同随机种子、两种动作每个配对种子均需至少 0.5 原生奖励差且方向一致、不能复用历史轨迹，以及 RSI 仅从训练任务采样并要求严格成功混合。首个真实采集尝试在首状态完成 anchor、前缀回放和动作发现之后，尚未续跑时，于候选动作的日志序列化阶段触发 `KeyError: index`。首轮日志和部分证据已归档到 `b-first-failed/`。这批轨迹不进入后续训练。原 Codebuddy 已修复单动作记录并跑通 29 项 CPU 检查。由新目录重跑，首轮 12 次调用已计入原冻结预算。未开始 DPO、在线评估或 RSI。
- 单张 RTX 3060 Laptop GPU 顺序承载 A、C、B；Codebuddy 只做 CPU 编码与测试，不占 GPU。原 B 任务曾被协调者自己的 steer 意外中断，已恢复 Codebuddy 原线程；随后临时接手的 Sol 也已停止，因此当前 B 代码写权限回到原 Codebuddy。该纠正事件、启动器及运行摘要写在 `workflow-attribution.json`。本轮无 Kaggle 提交。
- 纯 CPU 检查为 `python -B arms/abc-round/b_selftest.py`，A/C 结果检查为 `python -B arms/abc-round/verify.py arms/abc-round --include-c`，成对影响计算及资格选模为 `python -B arms/abc-round/compare.py arms/abc-round arms/abc-round/comparison.json`。最终固定候选后才可使用既有 holdout，一次温度 0 盲测；本轮尚无已接受且优于 M0 的候选。

## 2026-11-22 三线对照 · 实测终态

- A 本机 12 题严格成功 9/12、有效终局 12/12、均值 0.72560764。旧六题 4/6、6/6、0.65833333。111 次开发环境调用，GPU 进程 7.03 分钟。
- C 本机 24 条训练轨迹，20 个原生有效终局，6 组 leave-one-out 中 2 组提供差异回报并完成 2 个优化器步。2 步均改变 LoRA 参数，严格采样与梯度 logp 共覆盖 1,238 个助手动作 token。236 次训练调用，GPU 进程含开发评估 32.59 分钟。与 A 逐题的严格成功及奖励值完全一致，12 题 9/12、12/12、0.72560764，旧六题亦无差异。候选达到保留门槛，但盲测准入要求正向收益。
- B 首轮单动作序列化缺陷已修复，29 个 CPU 测试通过。修复前 12 次调用和重跑 452 次均计入预算。重跑 18 个状态、28 条续跑，25 条有原生有效终局。任务 21742 的两次配对种子差均为 0.95625，按状态限额只输出 1 个训练对，开发对为 0，未过最低数据门槛。重跑 GPU 进程 29.48 分钟。未启动 DPO、B 在线开发评估与 RSI。
- 最终保留 SFT-183 M0；`arms/abc-round/comparison.json` 无入选候选，未启动新 200 题盲测。新盲测锁指纹及历史结果保留。本轮未提交 Kaggle 作业。最终验证与复现见 `arms/abc-round/comparison.md`、`verify.py`、`verify_b.py`、`REPRODUCE.md`。
- 复核绑定的 SHA256SUMS 哈希为 `47673f293e160c9ddecd417816baee36f17e550e882ce8ed382ebf4f532a7c61`，独立复核无待修项。该版清单保留为 `SHA256SUMS.reviewed`。复核后补测本机资源回收，并按保存日志时间将 Markdown 首轮 GPU 进程耗时推算更正为 1.79 分钟，实验实测文件哈希未变。WSL 无实验 CUDA 计算进程、端口监听或占用的 GPU 锁。

## 2026-11-22 B 线起点 · 新配对种子实测

- 从冻结的 SFT-183 M0 分别重新生成锚点并现场回放。训练起点 `train-21742-b6` 在搜索并打开商品后比较两个门宽选项，新配对种子 `20816888/20816889` 的原生终局奖励均为 1.0 对 0.04375，逐种子差均 0.95625。开发起点 `dev-12066-b4` 在搜索后比较打开两个商品，新种子 `20890583/20890584` 均为 −0.30 对 −0.85，逐种子差均 0.55。8/8 续跑有原生有效终局并校验了共享观察。前缀、动作与运行命令见 [B 起点实测](arms/abc-round/B-START.md)。
- 本次训练 1 对/1 任务、开发 1 对/1 任务，按每状态 1 对封存并与历史同状态去重计数。原 DPO 准入仍需训练至少 8 对/3 任务及开发 2 对/1 任务，按每任务至多 2 个训练对实际需要至少 4 个训练任务。未启动 DPO、候选在线评估、RSI、盲测或远端作业。
- 初采账本为 12＋452＋106＝570/576 次，余 6 次。RSI 预留 192 次。本轮 WSL 进程退出 0，释放 GPU 锁，未见实验 CUDA 计算进程或 5700/8003 监听。原始 [收据](arms/abc-round/b-start-r1/receipt.json) SHA-256 为 `ae694ede0525932c201e6b5cdb3a0fa4d887d71d5312f60243e55b1a87f6c80e`。
- CPU 自测 29 项通过，原 B 终态与新起点验证器均退出 0。新证据清单 [B-START-SHA256SUMS](arms/abc-round/B-START-SHA256SUMS) 有 22 项，封存哈希 `ace8e89aad9441516a06e4626b8ce676d80817416331654e7291d9d47c3e0119`。Codebuddy 提供旧轮漏斗与开发近失证据，主控完成两例实跑及验证。续接需要扩充独立的新状态，新增运行单列调用预算。
- 独立复核复算原始证据，发现旧训练对可替换通过验证、复跑会误用初采账本两处问题。已绑定编码对与本次原始轨迹、分叉消息和配对种子，并将再次实跑改用显式独立调用预算和新输出目录。原始数据未变，初次复核清单已归档。修订版清单共 24 项，SHA-256 为 `149648247c23d439236e9ab571611778daf379e849e298439126581424ec5266`。本机复验拒绝旧编码对、错种子、错分叉消息和缺失或越界的复跑预算。
- 独立复核与复验均完成。复验对 24 项清单全部核哈希，旧对、错种子、错分叉消息的负例均拒绝，单列预算收据夹具通过。复跑入口的预算缺失、越界及旧目录均拒绝。修订后的再次回放入口已通过 CPU 验证，未再占用真实模拟器预算。初审请求 GPT-6.2 Sol / medium，复验请求 GPT-6.2 Sol / low，复验实际模型有记录，实际档位、请求级归因、token 与费用不可观测。[诊断记录](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3Ade452270-bc1e-455d-84d2-02f7eece2616%3Adelegate-task%3Ac6b951cc-8188-4db4-aa98-d983bad0879b) · [独立复核 B 的两个分叉起点](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3Ade452270-bc1e-455d-84d2-02f7eece2616%3Adelegate-task%3A6c2f973b-7132-4ff1-81cd-90cde1696c8d) · [复验 B 起点证据两处修正](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3Ade452270-bc1e-455d-84d2-02f7eece2616%3Adelegate-task%3A4c67364f-24c4-485f-94e1-219e51ac8aea)


## 2026-11-22 B 线组合续接 · 本机采样已启动

- 冻结的 [组合方案](arms/abc-round/B-COMBINED.md) 使用 SFT-183 M0，B 优先采规格选择并组合结果页商品选择，C 为固定对照。原协议、A/C 结果及账本保留。初采 570/576、RSI 预留 192。新预算为 930＋1200 次，阶段和划分各自限额。
- WSL 单 GPU 进程运行目录为 `arms/abc-round/b-combined-r1`。`verified-0/verified.json` 的 1 个训练对和 1 个偏好开发对均已绑定原始证据，并用当前编码器复算。新锚点与续跑只从冻结任务现场采集。过程见 `process.log`，退出码以 `process.json` 为准。运行中不得重复启动。
- 已通过原采集器 29 项 CPU 测试及 A、C、旧 B 回执复验。原始启动指纹为 `inputs.launch.sha256`。运行中的复核修订及其前后哈希见 `manifest-revision.json` 和 `decision-key-revision.json`。同一商品规格页只因搜索词改变而再次出现时，合格数据计数仅留一个决策状态。

## 2026-11-22 B 线组合阶段一 · 中断收口

- 阶段一采样在偏好开发状态 `dev-16252-b8-585b44b7c287c417` 完成后中断，未进入训练、RSI、DPO 或在线评测。没有提交远端作业，也没有读取 holdout 内容。
- 已产生 499 次成功模拟器 POST，训练侧新轨迹包含 `train-21742` 的一个复现对，但其决策页与历史起点相同，按冻结去重规则不计新对。其他状态主要是单动作或逐种子奖励差不足 0.5。阶段一没有形成完整数据门禁。
- 中断证据在 `arms/abc-round/b-combined-r1/stage-1/interruption-evidence.json`，其日志和 JSONL 文件哈希已写入。由于阶段采样计划和复核脚本仍需一次完整收口，阶段二未启动。

## 2026-11-22 购买前 verifier 离线可用性验证（只读，无训练、无模拟器）

- 结论：Reward v3 比较器**可以**转成购买前的确定性商品 verifier，但只能做成"goal 进、候选侧字段出"的服务端判定，不能做成 Gold-free 打分器。脚本 `tools/verify_prepurchase.py` 只读 `m0-trajectories.jsonl`，用购买前详情页公开状态重建商品字典并复算 `evaluate_purchase`。
- `kaggle-out/stage-a/pairs/m0-trajectories.jsonl`：160 条 rollout、137 条成交，快照覆盖 137/137，与记录 `reward_detail` **完全一致 137/137**，`delta_max=0`，4/4 `reward_unverifiable` 在购买前即可判出。
- `kaggle-out/v6/pairs/m0-trajectories.jsonl`：768 条 rollout、695 条成交，一致 688/695（0.989928）。7 条不一致全部来自 task 14318：`product_summary` 把 `key_attributes` 截到 10 条（`engine/observation.py:29-31`），第 11 条 "高度可调" 不在轨迹里；排除这 21 条触顶商品后一致率为 **1.000000**。服务端 verifier 直接读 `product_item_dict` 不会有此损失。
- 参考侧换成"只从 instruction 文本抽"（leak-free 对照）后一致率仅 0.584 / 0.596，说明 `category`、`attributes`、`instruction_options`、`expected_brand/model` 必须来自 goal；数字守卫（`不超过|预算|元|¥` 附近纯数字不当型号）把该对照从 0.36 提到该值。
- 泄漏守卫：`leak_hits=0`（verifier 回显的每个候选值都必须已出现在 Actor 可见 observation 文本里）；Gold 只在 `gold_goal()` 一处读取，`public_view()` 不含 `goal`/`expected_*`/`attributes`。7 项守卫测试通过：`python -m unittest discover -s results/VERP-minimal/tools -p "test_*.py"`。
- 复跑命令：`python results/VERP-minimal/tools/verify_prepurchase.py --trajectories results/VERP-minimal/kaggle-out/stage-a/pairs/m0-trajectories.jsonl results/VERP-minimal/kaggle-out/v6/pairs/m0-trajectories.jsonl --out results/VERP-minimal/kaggle-out/verifier-report.json`。报告在 `kaggle-out/verifier-report.json`（每文件 summary + 逐轨迹行）。
- 未做：未接入环境、未改 reward、未参与训练、未做购买前拦截。`evaluate_candidate_eligibility` 仍只服务 abstain 计数；要改成拦截属于环境行为变更，需单独一轮决策。


## 2026-11-22 购买前 verifier A/B runner（off vs advice，未跑服务）

- 新建 `arms/verifier-ab/`：`verifier_ab.py`（单一真源加载器 + 逐臂审计 + 哈希）、`runner.py`（`selftest`/`preflight`/`run`，不 spawn 进程）、`compare.py`（按任务配对 + 门禁）、`test_verifier_ab.py`、`README.md`、`SHA256SUMS`。
- 服务端判定落在 `web_agent_text_env.py`：`prepurchase_decision()` 单次调用 `evaluate_purchase`，入参与 `done()` 同源（`product_item_dict[asin]`、`session["goal"]`、`session["options"]`、`session["price_resolution"]` + `environment_config["reward"]`）。映射 `gold/valid_alternative→accept`、`partial→partial`、`wrong→reject`、`unverifiable→unknown`，其它 reward_type 回落 `unknown`。gold 与 valid alternative 合并且不输出 asin 命中，故不泄露目标。
- 只在 `product_detail` 页、且 `SHOP_PREPURCHASE_CHECK` 为 `advice/on/1/true` 时附加 `{"decision": ...}`；默认 `off`，未设变量的既有脚本 `observation_state` 不变。搜索页、信息子页、终局页不附加。
- `rollout.py` 新增 `prepurchase_advice_line()` 与 `advice=False` 形参，在**投影之后**追加一行 `prepurchase_check: decision=<v>` 并记入 `step["prepurchase_check"]`；`collect_tasks` 透传。系统提示、tool message 结构、`env.history`、终局字段、动作守卫均未改。
- 未改 `pack_api.py`、`shop_agent.py`、渲染器、投影器、Reward v3。`pack_api.py` 通过 `os.environ` 继承开关，`shop_agent.py` 因此无需改动。
- CPU/replay 门禁全部通过：`python -m unittest discover -s arms/verifier-ab -p "test_*.py"` 20 项 OK；`python -m unittest discover -s tools -p "test_*.py"` 7 项 OK；`python -B arms/verifier-ab/runner.py selftest` 退出 0。
- 回放门禁用 `kaggle-out/stage-a/pairs/m0-trajectories.jsonl` 的购买前公开快照重建入参，137 条购买全部可复算，判定与记录 `reward_type` 桶 **0 处不一致**（accept 83+、partial 47、reject 3、unknown 4），注入行 `forbidden token` 命中 0。
- 文件 SHA-256 见 `arms/verifier-ab/SHA256SUMS`：env `30b85867769bc7bb46eaa08402aba7ddeee874641df52f730d86ead22e8954b4`，rollout `61a09026075a5387e0fa444b2d130ef66345b625b0ddbb46ecfdd37ea708e37e`，runner `a2518e2d6c86081949148297645b4dda495c76c6d9d4be6f5531cdaecbc794ce`，compare `7c7ee3b711ae0da9287a463c2cf32f89fdc445e04f9c65ed205c1625f79ebebc`，verifier_ab `6a858fea32310a6ffbd6c89497e9e41c7bea5a97ffc8e14af6a8d44597e77226`，测试 `04aacccfb477c19a28e57a899a0916c69a74f6925aed5b3dcd6a750ee65bd1bc`，README `6adc023cb66cd2b41500c219393fad82e275af8c5adc9ebd2a9314d09432c7dc`。
- 未做：未启动 simulator、未启动模型服务、未训练、未跑 Kaggle、未占用 GPU。真实两臂采集需服务就绪后按 README 执行 `preflight` → `run --arm both` → `compare.py`；off 臂与 advice 臂可共用同一个已开开关的服务，差异只在是否追加那一行。

## 2026-11-22 18:xx · scheduled monitor takeover

- 原线程已 completed，最后活动后超过两小时无可验证推进，未发现仍在运行的外部 SFT 作业，监测线程按授权接手。
- 新建 `arms/sft-full/dataset/build_dataset.py`，读取教师源 `upstream/data/sft_pure_v4/all.jsonl`（1192 条），排除与既有 GRPO 训练集重叠的 6 个 task_id `[7682, 8993, 11298, 12380, 14953, 17219]`，按固定 SHA-256 键切分 96 条 validation 与 1090 条 train。脚本断言三者零交集。
- 本地构建通过。manifest 记录 train SHA-256 `7abf6ef0ec933da20de066c080e2013c728581260d9a9089d94b176d79a1ccf3`、validation SHA-256 `210c7ac4dfddfd75b1455bca312e2cddfdd854288ed951f7f4b93a1bff216b97`。
- 已成功提交私有 Kaggle 数据集 `lllll188/verp-sft-full-data`。相对路径上传触发 vendored CLI 临时路径错误，改用绝对路径后成功。尚未创建训练 kernel。
- 已生成并通过 `py_compile` 的 Kaggle kernel 源 `arms/sft-full/kernel_sft/`。配置数据集 `lllll188/verp-sft-full-data`，训练 1090/96 固定切分，Qwen3.5-2B、QLoRA FP16、8192 token、2 epochs、lr 1e-4，并按每 125 steps 保存恢复点。运行时 checkout 固定 upstream commit `13d2b636c0725d4e0c738b8c2eb1eb3b7592bae5`，Transformers 固定 `7ea2320c76117e6742364808a666ef6f2fb40a67`。
- Kaggle kernel version 1 首次启动在 3 秒内失败，原因是 Kaggle script kernel 仅上传指定 `code_file`，没有上传旁置的 `run_sft.py`。下载日志确认在训练开始前失败，没有产生训练或 GPU 检查点。
- version 2 已运行到训练首步后因 8192-token 全词表 logits 显存溢出而失败（CUDA OOM，GPU 可用显存约 507 MiB，需分配 12.68 GiB），未形成任何有效 checkpoint。已下载并检查完整 kernel 日志及 `train.log`，确认数据校验、upstream checkout 和依赖安装均成功。
- 版本 3 内嵌既有验证通过的 action-token-only loss，模型只投影监督 action token 的 logits，继续用 QLoRA FP16、8192 token、2 epochs；checkpoint 每 109 steps，最多保留 25 个，数据/版本护栏保持不变。`py_compile` 通过，Kaggle push 成功，2026-11-22 22:22 UTC 回读状态 `KernelWorkerStatus.RUNNING`，timeout 38160 秒，slug `lllll188/verp-sft-full-teacher`。
- 下一轮查看版本 3 运行日志和 checkpoint。完成后下载至 `arms/sft-full/kaggle-out/`，按 validation loss 做开发集选模；若错误先依日志做针对性修复。DPO/RSI 和最终盲测仍待最佳 SFT 冻结后进行。
- 本机训练环境没有 `transformers`/`torch`，训练必须在 Kaggle GPU 执行。DPO/RSI 和最终盲测仍待最佳 SFT 冻结后进行。

## 2026-11-23 monitor update

- 2026-11-23 09:25 UTC correction and recovery: version 6 log confirms child training exited with CUDA OOM at step 11/943 after about 723 seconds, before the first step-25 checkpoint. Kaggle outer status remained RUNNING, but lastRunTime stayed at 01:19 UTC; this is not evidence of active training. Version 6 had 943/1090 train rows kept at max_length 8192 (147 dropped), and two epochs would require about 20.9 hours at the observed 40-second step time, exceeding the 38160-second kernel cap.
- Changed the next run to max_length 6144, one epoch, logging every step, save every 25 steps. Dataset/split hashes, base model/revision, QLoRA action-token objective, learning rate, optimizer batch, and seed stay fixed. Loader drops examples over max_length rather than truncating; actual kept count must be read from the new train log. `python -B -m py_compile arms/sft-full/kernel_sft/run_sft.py` passed.
- Kaggle kernel version 7 push succeeded at 2026-11-23 09:25 UTC, same slug `lllll188/verp-sft-full-teacher`, T4, 38160-second timeout. Version-level RUNNING/QUEUED state and fresh step logs still need verification. The hourly monitor remains enabled and now checks the latest kernel version; when a checkpoint appears it downloads/verifies/reports it and does not submit follow-on training.
- Independent review confirmed the version-7 changes are directionally correct but not release-safe until a live step and checkpoint are observed. It also identified the prior OOM allocation as the FP32 logits/softmax buffer from `F.cross_entropy(logits.float(), ...)`. Version-7 live logs now show dependency/model setup warnings and no optimizer-step line yet. The outer RUNNING status remains insufficient evidence of training progress.

- 2026-11-23 09:24 UTC version-6 check: Kaggle version `lllll188/verp-sft-full-teacher/6` still reports `KernelWorkerStatus.RUNNING`; Kaggle list reports lastRunTime `2026-11-23 01:19:44 UTC`, about 8 hours earlier. Version-specific output log contains a CUDA OOM traceback at train step 11 (elapsed child runtime about 723 s), before the configured first checkpoint at step 25. No checkpoint, completion receipt, or fresh train summary was found. This is a confirmed disagreement between the outer Kaggle worker status and the training subprocess log. Do not treat the RUNNING label as evidence of ongoing optimizer progress. Preserve this run and the hourly monitor; do not submit another version until a terminal state or explicit user instruction.

- 2026-11-23 01:20 UTC: version 5 completed 11 optimizer steps, then failed during backward with CUDA OOM (requested 1.54 GiB). Loss was 0.7113 at step 5 and 0.6316 at step 10. No checkpoint had been saved. Version 6 restricts CUDA visibility to GPU 0 before torch import, explicitly sets train/eval microbatch to one, enables expandable allocator segments, and saves every 25 steps. This avoids Trainer's automatic multi-GPU batch expansion and retaining multiple row graphs. Syntax compilation passed and version 6 push succeeded. Full SFT, checkpoint selection, DPO/RSI and final evaluation remain pending.

- SFT kernel version 3 failed before training because `shopping_grpo` was not importable after editable installation. Version 4 adds the fixed upstream `src/` directory to `sys.path` and was pushed successfully.
- Version 4 keeps the action-token-only loss, QLoRA FP16, 8192 context, two epochs, and checkpoint safeguards. Latest Kaggle status is `KernelWorkerStatus.RUNNING` for `lllll188/verp-sft-full-teacher`, with 38160-second timeout. Training output is not yet available.
- Version 4 reached model loading and tokenized 1090/96 rows, then failed because the trainer supplied a batch shape larger than the original single-row action-loss shim accepted. No checkpoint was produced. Version 5 now computes action-token loss row-by-row for any batch shape, retains logits projection and all dataset/model guards, passed `py_compile`, and was pushed. Current status is `KernelWorkerStatus.RUNNING`.

## 2026-11-22 R0/R2 offline smoke

R0/R2 runner, scorer and comparison are in `arms/rerank-ab/`. R0 uses one attempt per task and R2 uses four. The scorer uses the last public product observation and the title/category/price/key_attributes/selected_options whitelist. Rollback scope is `arms/rerank-ab/` and this handoff paragraph.

`tier_decision.py --files 3 --gate stable` initially returned T3 (T1 paused). The final change includes score protocol, scorer, runner, comparison, documentation, handoff and generated offline smoke outputs. `runner.py selftest` and offline `compare.py` both exited 0. Six archived task trajectories were replayed as 6 R0 and 24 R2 rows with identical candidates per task, so comparison deltas are zero by construction. See `arms/rerank-ab/runs/offline-smoke/`. No service was started. Fresh rollouts and independent review are pending.

## 2026-11-23 workspace cleanup and Python example

- Added a root README identifying `s1_token_level_base.py` as an illustrative PyTorch example, not the experiment training pipeline, and linking the live handoff. The root has no dependency manifest; this example imports only PyTorch, while experiment dependencies remain pinned in their own scripts or upstream files.
- In `s1_token_level_base.py`, use `from torch import nn`, move `torch.manual_seed(0)` into the script entry point so importing the module leaves caller RNG state unchanged, and apply Ruff formatting. Direct script output remains unchanged.
- Verification passed: `python -m ruff check --no-cache s1_token_level_base.py`, `python -m ruff format --check s1_token_level_base.py`, `python -B s1_token_level_base.py`, an import RNG-state assertion, and `python -B -m compileall -q -b s1_token_level_base.py`.
- Independent semantic review by a fresh Codex Sol completed with no actionable findings. The reviewer confirmed both fixed hashes, script output, Ruff checks, and RNG preservation on import. Reviewed code SHA-256: `36b7aaa8a24b1ac3bcfbe4ca35a600057015708abfbf69bcdd779f2ea135c3578`; README SHA-256: `d6f60ce57703c27c740165e5ce410bc43c96adb003d565a08a8368d111dd182f`. See the [independent review](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/thread:delegated-task:command%3Amcp%3A20b26855-c124-4d82-9613-c4913bbf3588%3Adelegate-task%3A40b89420-7f0d-42a1-b9a5-c416e4bb96f2).
- Removed 48 project-owned `__pycache__` directories containing 228 `.pyc` files (2,534,146 bytes) and the generated root `.ruff_cache`. Preserved caches under `upstream/` and `kaggle-client/`.
- No experiment data, model weights, evaluation evidence, credential files, upstream source, or upstream Git state were changed. No service, training job, upload, or external publication was run. First code commit candidate: `s1_token_level_base.py`; README is related entry-point documentation. Keep `results/VERP-minimal/STATUS.md` out of a code-only commit.

## 2026-11-23 SFT monitoring handoff

- T3 task `scheduled-task:e8dde041-fea1-48b7-aae3-8931b8bb32ac` is now bound to [VERP SFT checkpoint monitoring](t3-thread://v2/4e96f4c2-5d28-4473-9327-d4967090f070/mcp:573a4970-b1ac-407f-8f11-a0b64106161d). Enabled, interval 600000 ms. First scheduled check after transfer: 09:54:12 UTC.
- Check Kaggle version 7 status, version-specific logs, latest optimizer step timestamp and checkpoint files. On a checkpoint, download and verify hashes, report, and await explicit instructions before further submissions. The monitoring task stays enabled.

## 2026-11-23 SFT fault recovery

- Version 7 redirects Trainer stdout and stderr to train.log. Kaggle live silence therefore does not establish a training stall. The local kernel now mirrors both streams to Kaggle and train.log; syntax and isolated mirroring checks passed. The change has not been uploaded to the active version.
- The 10-minute schedule now owns diagnosis and recovery. Confirm the prior session is terminal before a replacement, and preserve, verify and report any checkpoint before further submissions.

- Kaggle saved the log fix as version 8 using --no-run. Version 7 still reports RUNNING and lists no output files; monitor version 7 for actual training and checkpoints. The version 8 status lookup also reports RUNNING despite the save-only response, so it cannot establish a new execution.

- Version-specific API follow-up: v7 returned a live SSE stream, last event at +243.524 s (gradient checkpointing warning), no END_OF_LOG observed, and no persisted log or files. This confirms the logging route, not optimizer progress or process exit. v8 was reported as saved with --no-run, but subsequently returned ERROR and a persisted nbformat NotJSONError log. Verify Kaggle script execution mode on the replacement rather than assuming v8 is a runnable release.

- Recovery package prepared at %TEMP%/verp-sft-kaggle-recovery. It uses a validated nbformat v4 notebook that runs the existing unbuffered Python trainer as a subprocess and preserves the dataset, accelerator and private metadata. Both the runner and wrapper compile. At 10:22 UTC, version 7 still returned SSE, zero output files and zero persisted log bytes. The documented cancellation endpoint requires a numeric session ID that the version-specific responses did not expose. Do not guess the ID or start a second GPU run while v7 may be active. Once v7 is terminal and no checkpoint exists, use the prepared notebook package for the replacement and verify consecutive optimizer steps.

## 2026-11-23 SFT recovery checkpoint

- Rechecked Kaggle after v7 output retrieval. Version 7 remains `KernelWorkerStatus.RUNNING` by explicit version query, while version 8 is `KernelWorkerStatus.ERROR`. Version 7 output contains only the v7 OOM traceback at child step 11 and no checkpoint files. The default kernel status resolves to the latest version and must not be used to infer v7 state.
- The v7 log SHA-256 is `0c41c6d6c3c0792e74fe4905d98fa0cb36265da68cf97f2cdb3c33700306322b`; downloaded output contains no checkpoint. A replacement push was attempted once after v7 had been observed as `ERROR`, but Kaggle rejected it with `Maximum batch GPU session count of 2 reached`. The subsequent explicit version query still reports v7 `RUNNING`, so no second submission is authorized.
- Recovery notebook `%TEMP%/verp-sft-kaggle-recovery/verp_sft.ipynb` was reduced to max length 4096 and passed local nbformat validation plus embedded runner AST validation. SHA-256 is `09835e2c6a4f0e16750d92aec44491c0cb06f08a44ab075af57a11b1d651e3bc`. Independent Sol review found no actionable artifact defect and requires downloaded step/checkpoint evidence for acceptance. The requested CodeBuddy read-only run was not retrievable from the host after repeated waits, so its capability/result remains unavailable.
- Keep the 10-minute monitoring schedule enabled. Do not guess a cancellation ID. Resume replacement submission only after an authoritative v7 terminal state and confirmation that no checkpoint exists.

- CodeBuddy recheck found and explained a blocking regression in the prepared notebook: `max_length=4096` would keep only 1/1090 train rows and 0/96 validation rows, causing a pre-training exit. Restored the embedded runner to `max_length=6144` and added 128-token chunked cross-entropy over supervised logits. The corrected notebook passes `nbformat.validate` and embedded runner AST parsing. New SHA-256: `cac449b16e0a68f8a025f2d42d2a8eba1bb8f390844ff1ad8e811b627d7b5c85`.
- Explicit Kaggle query still reports v7 `KernelWorkerStatus.RUNNING`; no submission was made after this correction. The corrected package remains staged for one replacement only after v7 reaches an authoritative terminal state and no checkpoint is found.

- After the user cancelled v6/v7, Kaggle acknowledged v7 cancellation and published 16 checkpoints from step 25 through 400. The earlier v7 OOM/absence-of-checkpoint conclusion is superseded by v7's published trainer state (400/669). Latest checkpoint locally downloaded to arms/sft-full/kaggle-out/v7-latest/verp-sft-full/output/adapter/checkpoint-400, nine files and SHA256SUMS verified by local readback. Older checkpoints downloading to kaggle-out/v7-cancelled. No training submissions pending explicit resume instruction.

- User authorized resume from v7 checkpoint-400 (400/669). Verified all nine files, uploaded them privately as lllll188/verp-sft-v7-checkpoint-400 and confirmed dataset ready. Submitted Kaggle version 9 with explicit --resume-from-checkpoint, in-kernel SHA-256 and global_step=400 checks, unchanged 6144-token v7 training settings and mirrored logs. Follow v9 only and verify optimizer steps beyond 400.


- 2026-11-23 continuation: version 10 failed before training because the submitted notebook had no `metadata.kernelspec`, raising Papermill `No kernel name found in notebook and no override provided`. Added and locally validated a Python 3 (`python3`) kernelspec. Versions 11 and 12 now report `CANCEL_ACKNOWLEDGED`; neither produced output. Version 12 metadata correctly enables T4 GPU and attaches the ready checkpoint dataset plus SFT dataset. Its notebook contains checkpoint hash verification, `global_step == 400` guard and explicit `--resume-from-checkpoint`. The cancellation happened before training could be verified, so a fresh retry still needs an active Kaggle session. The monitor is enabled for v12 but its last run reports failed, so scheduling is not currently verified operationally.
- Full v7 checkpoint download completed. Validated trainer global_step and nine nonempty files for each of 16 checkpoints (25 through 400), wrote all 144 SHA-256 entries under kaggle-out/v7-cancelled/verp-sft-full/output/adapter/SHA256SUMS, and matched checkpoint-400 against the separately downloaded copy.

## 2026-11-23 SFT v7-400 offline relay

- Two local subagent checks identified the full WSL Qwen/Qwen3.5-2B snapshot at revision 15852e8c16360a2fea060d615a32b45270f8a8fc and reviewed the offline launcher. The prior remote model download exited before training. A fresh SSH check found the single RTX 2080 Ti idle and confirmed all nine step-400 checkpoint hashes.
- Transfer is from local WSL to the server data disk via SFTP. Nine small files were transferred and hash-verified. The 4,548,221,488-byte weight shard is being uploaded as a .part file and atomically renamed after the server SHA-256 matches the local file. The server makes no outbound downloads in this attempt.
- Remote /root/autodl-tmp/verp-sft-full/run_sft_offline.py (SHA-256 c3935779e906b3b255f5dfb29643ff04b718323be6bd9a17814dba558a2d1530) uses the uploaded snapshot, installed dependencies and unchanged FP16 QLoRA, 6144-token, batch-1 configuration. The locked launcher was started as PID 2830 and waits for the verified shard. Logs are in session-offline-v7-400.log and output-offline-v7-400/train.log under the same directory. Resume is unverified until consecutive steps beyond 400 are logged and checkpoint-425 is written.

## 2026-11-23 Kaggle resume from v7 step 400

- User authorized one private submission to the existing Kaggle kernel `lllll188/verp-sft-full-teacher` to resume v7 at step 400/669. Live version-specific queries for v7 and v12 returned `CANCEL_ACKNOWLEDGED`. Checked both input datasets are ready. Downloaded their current bytes from Kaggle and matched all nine checkpoint files and both SFT JSONL splits to the verified local v7 evidence. Trainer state records step 400, 669 max steps, batch size 1 and one epoch.
- T3 per `tier_decision.py --files 1 --irreversible --gate stable`. The staged Notebook uses Python 3 and mirrors logs to Kaggle and `train.log`. It uses v7's Qwen/Qwen3.5-2B revision `15852e8c`, upstream and Transformers refs, requirements, FP16 QLoRA, 6144 tokens, batch size 1, one epoch, save every 25 steps, one visible GPU on T4 and the 38160-second session limit. It checks the two fixed split hashes and nine checkpoint digests and supplies `--resume-from-checkpoint` to Trainer. The request pins the image digest returned by the v7 pull. Notebook validation, both compilations, v7 runner comparison, checkpoint guard corruption test and log mirroring test passed. Local Git's pinned upstream source confirms the expected epoch-save patch anchor and Trainer resume argument.
- Fixed files in %TEMP%/verp-sft-resume400/submission. SHA-256 of `resume.ipynb` is `b859acfa989e789cf78845966b49c42fd4c66e06cd5fa9404d6487ad2f807bb0`, and SHA-256 of `kernel-metadata.json` is `346a778d09fe03ab2259a02aaab112a54b080e3e7490a696b34c3e12508f2014`. The v7 source pulled from Kaggle hashes to `6d1e6fe9fccbce69888e4ffd8096e03e1b112df2d576afa0f49c50db2e161cc9` as downloaded on Windows.
- 13:59 UTC Kaggle accepted the single push and created version 13 with accelerator NvidiaTeslaT4 and timeout 38160. Version-specific readback matches the reviewed cells, Python 3 kernelspec, private metadata, image digest and both datasets. Initial v13 status was QUEUED. CodeBuddy independently matched checkpoint and split data and identified the missing kernelspec in the old staging directory. The submitted package fixed it and passed fresh Codex Sol semantic review, including the upstream progress callback and log mirroring. Follow v13 for real optimizer steps 401/402 and final training output.
- 14:16 UTC Tabbit confirmed the Active Events panel shows v13 as Queued with GPU T4 x2 and one active event. Logs displayed 0 B of output. The version-specific Kaggle status API agreed and returned an empty failure message. GPU quota reported about 9 h 20 min remaining, versus the requested 10 h 36 min cap. Kaggle did not disclose a reason for the queue. Steps 401/402 remain unverified.

## 2026-11-23 Kaggle interactive draft resume

- 14:25 UTC The user cancelled batch v13 and started the GPU Draft Session in the existing Kaggle Notebook editor. Kaggle API confirmed v13 CANCEL_ACKNOWLEDGED. The editor showed both input datasets, an unexecuted training cell and no training directory. Ran the existing cell once in that draft. Its output then printed Verified nine checkpoint files at step 400/669, and /kaggle/working/verp-sft-full appeared. Use the interactive editor cell output and file tree for progress. The existing scheduled monitor now targets this draft and is paused. No additional batch version was submitted.
- 14:28 UTC Verified the draft resumed training from v7 checkpoint-400. Interactive cell logged step 401/669 (loss 0.0404, 20.8 s, 7.4 GiB) and step 402/669 (loss 0.4870, 20.0 s, 8.9 GiB). Tokenization kept 669 train and 62 validation rows at 6144 tokens. Checkpoint-425 and final step 669 remain pending.

## 2026-11-23 Concurrent validation on the second Kaggle T4

- 14:40 UTC Confirmed the existing Draft Session has two T4s. Ran a separate Python kernel in the same draft and bound it to physical GPU 1 by UUID. An FP16 2048x2048 matrix product returned the expected 2048.0. nvidia-smi matched the test PID to GPU 1.
- Loaded the cached Qwen/Qwen3.5-2B revision 15852e8c with NF4/FP16 and the v7 checkpoint-400 LoRA on GPU 1. Scored one held-out SFT validation row using the existing action-token mask. Task 10232 had 5052 input tokens and 202 supervised tokens, cross-entropy 0.18029, forward time 3.12 s and peak PyTorch allocation 4106.7 MiB. The original training log advanced from step 418 to step 441/669.
- The test kernel acknowledged shutdown and the editor showed physical GPU 1 at 0 Bytes. The session record remained listed after the delete endpoint returned HTTP 500. The test covers concurrent validation on separate GPUs. Dual-GPU training throughput has yet to be measured.

## 2026-11-23 Kaggle draft GRPO-lite, with independent DPO and RSI continuations

- Workflow tier T3, `tier_decision.py --files 6 --cross-module --ambiguous --gate unstable`. The user requested two Codex Sol agents with `reasoningEffort=low`, one per branch. Both returned runnable branch entry points and CPU preflight evidence. A historical CodeBuddy task was interrupted without a result. The coordinator ran syntax, content hash, input separation and Kaggle runtime checks. A separate third review was not run.
- The current protocol freezes one GRPO-lite adapter. A starts DPO from its exact hash and the fixed independent Stage A simulator pool (160 trajectories, SHA-256 `4c0cd0a015cdda8fe79a9c560985ff058660f2d2de9c21fac48f0a99e60b2504`). A's CPU preflight found 45 aligned training pairs across nine tasks and 14 development pairs across five tasks. This draft is a one-update DPO smoke. B starts fresh RSI sampling from the same frozen adapter. B uses six separate GRPO train tasks and a minimum of eight pairs across three tasks. A and B use separate output directories. Shared rollout panel uses task IDs 8107, 4128, 9316, 19430, 10077, 14141 and respective seeds 20261121 through 20261126. Live checks confirmed no overlap among A's pool, B's task IDs and the shared evaluation panel. The two branches run one at a time on physical T4 index 1.
- In the existing Kaggle draft, isolated kernel confirmed GPU 1 UUID `GPU-b21cf629-a438-2517-2c70-fb3561d81999` and GPU 0 still training. It reverified all nine v7 checkpoint-400 files, found exact cached base revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, copied the simulator into the separate `/kaggle/working/verp-gpu1-fork` directory and rebuilt its authentic 23,421-product index (SHA-256 `a53b9017798bb7c4e9ef53c9a83b2613484fef8ee9f4834f9059b26d7cc4f657`). The first GRPO launch exited before any rollout because the inherited simulator launcher expects the inner `shop_env` directory. Re-launched with the corrected path, leaving first-run evidence in `grpo.log` and `grpo/`. No Kaggle batch version was submitted.
- Corrected GRPO-lite run `grpo-r2` uses at most four groups of K=4, up to two optimizer updates and skips zero-variance groups. Its first completed native Reward v3 rollout, on task 17311, scored 1.0 in 100.7 s. Main SFT advanced from step 463 to 499/669 during setup and launch. `chain.log` waits for a successful GRPO exit and `fork-status.json` records each continuation and panel evaluation status. The shared code supports a replacement full-SFT input via `draft_grpo.py train --base-adapter`. Code files and receipts are under `local-wsl/draft_*.py` locally and `/kaggle/working/verp-gpu1-fork` in the draft. GRPO optimizer updates, frozen adapter, branch GPU results and gains were still pending at this checkpoint.
- The FP16 run completed 12 genuine rollouts. Tasks 17311 and 21742 scored 1.0 on all four seeds. Task 1588 scored 1.0, 1.0, 1.0, 0.04375, then the first backward pass produced a non-finite LoRA gradient norm before any optimizer step. The fork was blocked by the GRPO exit code. Retried task 1588 at its original four seeds (20261309?20261312) in `grpo-r3` with FP32 NF4 compute and CPU offload of saved backward tensors. The four Reward v3 scores reproduced exactly. The retry used code SHA-256 `8834020fb7f86ad93fbbd9785e705cbb7080acc35ef911e706e12871803173cc`. No optimizer receipt was visible yet while SFT reached 606/669. The dependent branch driver was rebound to `grpo-r3` and waits in `chain-r3.log`.
- The FP32 GRPO-lite retry completed one optimizer step (939 action tokens, gradient norm 0.5362071) and froze weights `e7890defd59562ab677b46dc90369974e7c89088cf126c4f72b975372e1dbfc9`. Its six-task panel completed 3/6 strict successes and mean Reward v3 0.4454861. DPO first hit a non-finite gradient in FP16. The FP32 retry completed one smoke optimizer step from the same frozen adapter, with 45 train and 14 dev pairs available, one train pair used and two preference dev pairs scored. Preference margin delta was +0.00166285 and win flips were 0. All six shared online rewards exactly matched the common baseline. The GRPO and DPO adapter ZIP was downloaded and verified, including its four adapter member hashes.
- RSI initially stopped because its replay client did not forward observation projection and the first replay text differed from its anchor. The correction forwards the same projector and keeps exact prefix verification. The rerun reuses the six fresh anchors from this attempt with matching adapter, tasks, seeds and generation. Its first four replays passed on task 53. First attempt diagnostics were preserved in `rsi/`, corrected run is `rsi-r2/`, code SHA-256 `a7f114593a8f75b727eebd335b9c0a189bb8addc8d2475fdeb8c9c4355bc5689`.
- Full SFT completed 669/669 with reported train loss 0.1369 and validation loop 62/62. The runner displayed eval_loss=N/A. The final adapter ZIP was downloaded in byte ranges and verified with SHA-256 `3826cd4d38755d3201bd2d27a983d8926b6bf99807e2c817486a693dcbc23e21`. All nine archive member hashes passed, and the adapter was extracted to `arms/sft-full/kaggle-out/draft-final-669/adapter`. The weights hash is `965b3095672a5286289bea4cd13d2035e9784aa13c5a153f6fa248196e590f99`.
- After the main process released GPU 0, started the final-SFT frozen six-task panel on T4 GPU 0 (PID 1066, 4056 MiB) with a separate simulator copy and port 5701. Concurrent RSI on T4 GPU 1 (PID 1030, 11586 MiB) used port 5700. Both PID-to-UUID bindings were read back from nvidia-smi. Comparative SFT and RSI terminal metrics were still pending at this checkpoint.
- GPU 0 final-SFT panel exited 0. Six valid Reward v3 terminal results, strict success 3/6, mean 0.4989583 (+0.0534722 vs checkpoint-400-derived GRPO-lite). Task 14141 changed from -0.1854167 to +0.1354167. The other five task rewards matched. Local paired results are in arms/grpo/kaggle-draft-fork/paired-evidence.json. This is a common-panel reference for the final SFT adapter.
- GPU 0 briefly started the direct final-SFT DPO requested by the user and passed the 45/14 preference-pair preflight. The user then corrected the order to full SFT -> GRPO-lite -> independent continuations. The direct run was terminated at zero optimizer steps with no saved adapter (exit -15). GPU 0 started the new GRPO-lite run `gpu0-sft-baseline/full-sft-grpo` from the verified final SFT adapter, PID 1266, simulator port 5701. It uses the proven FP32/offload route on task 1588 with four original seeds. GPU 1 kept running the independent checkpoint-400-derived RSI with port 5700. Future branches from the full SFT generation require the new frozen GRPO-lite adapter.
- The user's final instruction was to keep the active configurations. GPU 0 completed one GRPO-lite update on the final SFT adapter with four Reward v3 rollouts (1.0, 1.0, -0.3, 0.04375), 1,002 action tokens and gradient norm 0.7575951. It exited 0 and its fixed six-task eval exited 0. Six valid terminals, strict success 3/6, mean reward 0.4989583, and every task reward matched the final SFT adapter. The full-SFT-derived GRPO-lite weights SHA-256 is `c9da8e0ce92b85014ce61b834cf41341947c288f1a1a27ad8644f2ce1e0dbc1c`. Local `arms/grpo/kaggle-draft-fork/verp-full-sft-grpo-draft-adapter.zip` and both members verified. See `full-sft-grpo-evidence.json` in the same directory.
- GPU 1's checkpoint-400-derived RSI completed its budget of 54 attempts, 45 native valid. It yielded 2 unique aligned preference pairs across tasks 53 and 147. The required 8 pairs across 3 tasks were unavailable, so it exited 3 with zero optimizer steps and no online RSI policy evaluation. Local `arms/grpo/kaggle-draft-fork/verp-rsi-draft-evidence.zip` includes raw trajectories, both aligned pairs, manifest, gate diagnostics and receipt. The SHA-256 of the ZIP and all five member hashes passed. Both T4s were at 0 MiB after the runs. No new branch was launched after the user requested keeping the active configuration.
- 2026-11-24 用户澄清两路的首要交付是 DPO 偏好数据。GRPO-lite 组内采样及 Reward v3 排序提供候选，须按同任务、共享前缀与观测、后续动作分歧、有效终局和奖励差形成可训练的 chosen/rejected。RSI 用回放和分支重采补充高质量配对。先比较产出数量、任务覆盖、奖励差、去重及每单位采样成本；使用相同初始策略和评估协议检验各数据源的 DPO 效果，两路分别有收益后再考虑合并。
- 上一轮 DPO 冒烟用的是固定 Stage A 独立池（45 训练对、14 开发对），只能证明训练入口跑通，未验证本轮 GRPO-lite 产生的数据。全量 SFT 的 GRPO-lite 只采了任务 1588 的四条轨迹，奖励有差异，但本地已下载产物只有权重和汇总，未核对原始轨迹能否保持同一上下文并形成合格配对。原始 `rollouts.jsonl` 由采样器写到 Kaggle 的 `gpu0-sft-baseline/full-sft-grpo`。
- RSI 归档实查有 2 个去重且对齐的 `open_product` 动作对（任务 53 和 147，奖励差 1.09375 和 1.85）。54 条总采样含 6 条锚点，48 条回放分支中 40 条奖励有效。候选比较主要因没有合格的成功/失败奖励区分（121 次）以及编码重复或平局（17 次）被过滤。现有两对低于本轮训练准入，但可用于审计配对质量。六题 adapter 成绩继续作为下游模型记录。

## 2026-11-24 Preference data only, from final SFT 669

- Recovered the exact four task-1588 raw trajectories, grouped score file, and source manifest from the prior final-SFT GRPO-lite run. SHA-256 of raw JSONL is e4dc935168f4659fa25f8601027926d3b1814a9bbc31ebdf84b089e9e6ebfc2b. CPU alignment exited 0 with zero strict pairs. Four reward-separated candidates failed the later-tool-divergence rule and two other candidate combinations failed the reward discrimination rule. Verified and retained the archive plus standalone report locally in arms/grpo/kaggle-draft-fork.
- Started two concurrent collection-only jobs in the same draft. GPU 0, PID 1802, port 5701 draws four independent trajectories per task. GPU 1, PID 1803, port 5700 draws one fresh anchor and up to four exact-prefix replays per task. Both use final SFT weights SHA-256 965b3095672a5286289bea4cd13d2035e9784aa13c5a153f6fa248196e590f99. Frozen train IDs are 1588, 16042, 17311, 21742, 2572, 19661. Preference-dev IDs are 7444, 18172, 17955. Eligibility checks excluded blind, downstream six-task dev, and original plus final SFT data. Collection code SHA-256 is 6ffcbeeba6f5cbd6d9b6df65cc663a1a5409facbf8454b0b4418ef5ab65e5b19.
- CPU alignment runs per source after collection. Archived legacy RSI pairs from tasks 53 and 147 remain bound to weights e7890defd59562ab677b46dc90369974e7c89088cf126c4f72b975372e1dbfc9. Both were independently checked against the 54 archived trajectories for Reward v3, shared token prefix, source IDs and verified replay. Sampling and CPU alignment execute without optimizer steps.
- GPU 0 completed the fixed 36-rollout budget in 39.3 minutes. All 36 had valid Reward v3. CPU alignment produced 1 train pair on task 16042 (gap 1.0708333) and 0 dev pairs. GPU 1 stopped on the third rollout after approximately 3m47s from its first trajectory timestamp due to a 1.22 GiB SDPA allocation failure. Its CPU alignment produced 0 pairs. No training or extra collection was started. Neither new source passed the 8 train pairs / 3 train tasks / 2 dev pairs gate.
- Both datasets were downloaded as separate ZIP files and verified at archive and member level. Local CPU audit checked the new GRPO pair and both legacy RSI pairs against their source trajectories, valid Reward v3, shared token prefixes, reward gaps and split eligibility. It found no duplicate aligned pairs across the three archives and no blind task overlap. The legacy RSI policy hash differs from the full-SFT 669 hash. Reports and archives are in arms/grpo/kaggle-draft-fork.
- After verified local recovery, stopped this Kaggle GPU Draft Session. At 17:45:35 UTC on Nov 23 (01:45:35 China time on Nov 24), Kaggle readback showed Draft Session off and 0 Active Events. The editor tab remains available.
- Closeout synthesis and interpretation of the two data sources are in [PREFERENCE-REVIEW.md](PREFERENCE-REVIEW.md). The archived results do not qualify for a new DPO run.

## 2026-11-24 SFT-669 long-prefix replay and bounded dual-T4 preference collection

- T3 scope covers the NF4 inference backend, collection and audit scripts, and this handoff. Tier decision returned T3 for `--files 8 --cross-module --high-risk --gate stable --product`. Collection and scoring only, with the original 8 train pairs / 3 train tasks / 2 preference-dev pairs gate.
- At the archived task-1588 failure prefix, the SFT-669 adapter generated with 12,804 rendered input tokens and matched the raw simulator observations. The local RTX 3060 diagnostic used a rebuilt SQLite index and allocated 2,217 MiB at peak. The Kaggle T4 smoke matched the original SQLite index SHA-256 and allocated 2,421 MiB at peak. Both used 1,024-token prefill chunks and a separately forced `buy_now` to check the real Reward v3 terminal (`-0.3`). The smoke is excluded from both data arms. [Remote smoke receipt](arms/grpo/sft669-pref-nov24/remote-smoke-receipt.json)
- Tabbit read six hours remaining on the Kaggle GPU T4 x2 quota. The user-started draft container began at 03:23:23 UTC. The preparation wrapper began at 03:26:33 UTC, and the collection supervisor began at 03:42:08 UTC. Both sample processes matched their own GPU UUID and isolated simulator ports 5701 (K=4 independent) and 5700 (two actions by two matched seeds). The supervisor caps each sampling arm at 32 minutes plus up to 15 seconds of termination grace. The session wall target is 65 minutes with time reserved for recovery and stop. Actual quota accounting is taken from the Kaggle UI.
- Frozen train IDs are 11552, 16840, 14950, 7548, 12874, 698. Preference-dev IDs are 20208, 23238, 19082. Isolated from original and final SFT, downstream validation and both hash-verified 200-task blind lists. Fixed transfer bundle SHA-256 `9725ebd28bf5999d488ca6d91f38c0ddfccee83aa9aa29903ec3cb423f52dffb`. The SFT-669 adapter was mounted from the private `verp-sft669-replay-inputs-nov24` dataset and all nine files passed SHA-256 verification before the GPU smoke.
- A midrun recovery archive was downloaded and verified against the remote SHA-256 `cdd12bc280b9c4063aca201e847850e9621556e0387e583611328ba85425ad0a` and all 17 member hashes. Three targeted `open_product` candidates from tasks 11552, 20208 and 16840 already passed a local template and action-mask re-encode. [Recovery checkpoint](arms/grpo/sft669-pref-nov24/verp-sft669-recovery-checkpoint.zip)
- Terminal readback confirmed both T4s at 0 MiB and no owned processes, including simulator processes. Both arms reached their wall boundaries (`timeout` exit 124) at 1,921.38 s grouped and 1,921.29 s targeted. Both CPU alignments exited 0. The smoke took 73.30 s on one T4. Sampling and smoke account for 65.27 GPU-process minutes, including load and termination. The two-card session occupied about 55m20s wall clock, about 111 card-minutes of reservation. The running UI rounded quota to six hours before and close to the end. Actual provider debit at finer precision is unavailable. Both arm logs were free of CUDA OOM. Draft Session off and 0 Active Events reverified after reload at 04:20:06 UTC. [Session closeout](arms/grpo/sft669-pref-nov24/session-close.json)
- Grouped K=4 saved 27 trajectories with 19 valid Reward v3 terminals. Six tasks completed all four attempts, with a partial seventh group held out of pairing. The arm retained 0 train and 0 dev pairs. Targeted saved 7 anchors and 26 branches, with 25 native valid terminals across both. Seven states were started, six completed both action-by-seed sets, and three retained one pair each. Train tasks 11552 and 16840 produced gaps 1.0708333 and 1.85. Dev task 20208 produced gap 0.921875. Each was identical across its paired seeds. All three differences are executed `open_product` selections. Retained pair rates were 0.00 and 5.62 per GPU process hour. Both datasets fell below the gate. No training or blind evaluation ran.
- The final archive SHA-256 is `dae6279fdd758d0a0870bb7358328edcc92df6b9fd7df5cf7306b1d9b0c05c84`, with 27 verified members and 15 matching executed-source hashes. Local CPU audit regenerated template tokens and divergence labels, checked raw and projected observation equality, actual simulator action divergence, native strict outcomes on each paired seed, split isolation, deduplication and final gate. Source logs and candidate outputs are retained in the original ZIP. Final audited data and its per-arm reports are under `arms/grpo/sft669-pref-nov24/verified/`. [Final archive](arms/grpo/sft669-pref-nov24/verp-sft669-pref-nov24-evidence.zip) ? [CPU audit](arms/grpo/sft669-pref-nov24/audit.json)
- The independent Codex Sol review identified possible false divergence from think or guard-blocked messages in the grouped collector, a lack of raw replay recomputation in targeted CPU alignment, and ambiguity in the runner's finished flag. The local audit resolves the first two for the delivered data, and terminal process and session evidence resolves the third for this run. The CodeBuddy read-only request was refused by its provider. No substitute was used. The visible review run confirmed gpt-6.2-sol, requested medium. Actual effort and request-level usage were unavailable.

## 2026-11-24 SFT-669 targeted expansion launch

- T3 for `--files 5 --cross-module --product --gate stable`. CPU preflight passed separation of both shards and blind exclusions, first-seed rejection and second-seed reversal checks. Local tokenizer reconstructed the original 2 train and 1 dev pairs. The two seeds for each archived action comparison encode identically, so each state contributes one pair.
- Kaggle preparation started at 04:50:26 UTC with 5 hours shown for T4 x2. Transfer SHA-256 `1ab8d0341f0cb06fb49467bc7f9eee8e2a25502c12f77cb768ccf4e346fa8da6`. Frozen plan SHA-256 `4af359b15d6a92594d7f4f559f3c619bfbdd15b0499cb5b690c74b180edf1331`. Plan contains disjoint tasks, rank rounds for alternate states, and a 40-minute per-card cap with a 65-minute session target and 12-minute recovery reserve.
- At 04:53:52 UTC, `train-first` PID 262 on port 5700 used 2310 MiB and admitted task 7548 for a full rerun. `dev-first` PID 263 on port 5701 used 2350 MiB and admitted task 20208. Both used different T4 UUIDs. Session deadline 05:55:26 UTC. The remote working directory is `/kaggle/working/verp-sft669-expansion-nov24`. Save the evidence ZIP locally before stopping the draft session, verify member hashes, and recheck zero active events. Collect and audit only, with DPO training held at the existing 8 train pairs, 3 train tasks, 2 dev pairs gate.
- Independent Sol review found that the initial combine audit used a different state key and did not independently require a successful replay probe and frozen seeds. Local audit revision `f1df92e28195d7e71406f08b09bdd6cfaf24b512975d10cddb33e6a40a284c81` now rebuilds the sampler's raw-observation state key for both archives and verifies the probe, seed slots, trajectory task and executed actions. A CPU regression reproduced all three prior pairs and rejected modified probe, seed and state-key evidence. The deployed sampler was already enforcing these checks.
- Exclusive browser ownership for monitoring, local archive recovery and draft shutdown moved to the assigned Sol operator. The root thread owns this status and final acceptance. A fresh session is unnecessary while this run remains active.

### SFT-669 targeted expansion closeout

- Both fixed shards exited 0 after 1701.252 and 1935.282 seconds, for 60.61 total GPU-process minutes. Their journals show 26 train and 8 dev state attempts admitted. The new data contributed 5 unique train pairs and 0 dev pairs. Among dev attempts, 7 failed the per-seed reward-gap requirement and 1 repeated the previously accepted state. Task 7548 passed on its full rerun.
- The combined audited pool contains 7 train pairs across 6 tasks and 1 dev pair. The 8/3/2 gate remains closed, with one train and one preference-dev pair missing. No optimizer or blind evaluation ran. The root verified the archive SHA-256, 26 member digests and both final pair-file digests. [Evidence](arms/grpo/sft669-expansion-nov24/verp-sft669-expansion-evidence.zip) · [Pair report](arms/grpo/sft669-expansion-nov24/verified/pair-report.json)
- Both T4s had no compute processes at terminal readback. Tabbit confirmed Draft Session off by 05:25:27 UTC and after refresh at 05:26:15 UTC, with 0 Active Events. The session ran at most 35m02s. The quota display showed 5 hours before and toward the end of the session. Exact provider debit remains unavailable. [Closeout receipt](arms/grpo/sft669-expansion-nov24/session-close.json)

## 2026-11-24 SFT-669 concurrent targeted continuation

- T3 for `--files 6 --cross-module --product --gate stable`. Baseline is 7 train pairs from 6 tasks and 1 preference-dev pair. The fixed plan has 14 train and 16 preference-dev tasks across six disjoint shards and passes local eligibility and held-out list checks. Plan SHA-256 `f56e2db78fc85fab53a438f7b283de65cf24d806f1f9fcb509b51a0df3ea5158`.
- Two T4s with 15360 MiB per card, up to three workers per card, added sequentially after real generation and memory checks. The supervisor checks for 4096 MiB for the incoming worker plus 2560 MiB headroom, captures per-GPU memory and tokens per second, and reduces concurrency on CUDA OOM. CPU simulation passed ramp, fallback, process-lock and archive checks. The expanded audit reproduced the previous 7/1 files byte-for-byte.
- Kaggle displayed 4 hours of weekly T4 x2 quota at start. Session deadline 06:59:35 UTC, collection limited to 40 minutes with at least 12 minutes for recovery. Initial supervisor stopped before worker launch because the bundle omitted `sft669_expand_run.py`. The corrected bundle `0b7f10e413f70067c5dfc6bf4f0e27a04aaf3ec8c9dab78ca980581474e66b7c` launched PID 251 in the same draft. At 05:58:09 UTC, the first two workers were starting on separate T4s, PID 264 on port 5700 and PID 265 on port 5701. No qualifying results yet. Remote directory `/kaggle/working/verp-sft669-concurrent-nov24`.
- Independent review found a swallowed CUDA OOM path via branch error journals and that the deployed worker gives all shards dev priority. The operator is checking live and archived branch/trajectory error records as well as stdout. The local supervisor now scans journal errors, reduces concurrency on discovery, and gives train-named shards train priority. This source revision is for a subsequent run. The active run retains its original source hash and ordering. The local combine audit now cross-checks concurrent worker bindings and records the prior archive hashes and any shard lacking a manifest.

### SFT-669 concurrent targeted continuation closeout

- The corrected collector ran to exit 0 within the same Kaggle Draft Session. Six manifests ran at three workers per T4 across the two observed UUIDs. Manifest, telemetry, GPU process, PID, and port bindings matched for all six shards. The collector sampled for 2389.094 seconds. The session upper bound was 2783.551 seconds from the continuation start.
- Terminal telemetry recorded peak observed card memory of 7513 MiB on GPU-bf74b2f9-85ac-5b3e-d6b3-f7cf619c474d and 7753 MiB on GPU-c51664e0-60be-f617-9b25-1096d16fb512. At three-worker occupancy, average generation throughput was 5.321 and 4.955 tokens/s over the sampled intervals, with peak interval throughput 35.031 and 39.281 tokens/s respectively. The scheduler admitted 10 train tasks and 16 dev tasks. Offline terminal scanning covered 94 branches.jsonl rows and 26 trajectories.jsonl rows. It found no OOM error fields, malformed rows, worker-log OOM, or CUDA OOM. No OOM fallback was used.
- The archive was downloaded to arms/grpo/sft669-concurrent-nov24/concurrent-evidence.zip, is 2,025,391 bytes, and has SHA-256 4f9ef3818ba68a780dec52d713544732ba31cac615546b33063b0f09a8f2da58. Its embedded SHA256SUMS verified 75 members. The plan SHA-256 is f56e2db78fc85fab53a438f7b283de65cf24d806f1f9fcb509b51a0df3ea5158.
- Tabbit read back Draft Session off and 0 Active Events at 06:42:03 UTC after reload. The quota display remained 4 hours for GPU T4 x2 and the exact provider debit was unavailable. The closeout receipt is arms/grpo/sft669-concurrent-nov24/session-close.json.
- CPU expanded audit completed with replay required. It verified 5 newly accepted train pairs and 10 newly accepted dev pairs. The merged audited pool is 12 train pairs across 11 train tasks and 11 dev pairs across 8 dev tasks. The 8/3/2 gate passed. Pair report is arms/grpo/sft669-concurrent-nov24/verified/pair-report.json.

## 2026-11-24 DPO from final SFT-669 on audited 12/11 pairs (handover)

- Takeover: the prior thread "数据与路线评估及下一步" was interrupted and settled; this work continues locally. User authorized "可以，开始跑dpo吧，你来负责协调".
- Frozen config: beta 0.1, lr 5e-6, seed 20261124, max 2 epochs; runner `local-wsl/dpo_final669.py` (FP32 NF4 compute, chosen-logp hard stop -0.15, dev-decrease early stop). Consumes audited pairs directly (`arms/grpo/sft669-concurrent-nov24/verified`: 12 train/11 tasks, 11 dev/8 tasks, require_replay true). Local preflight: all input_ids/labels aligned, max 4618/4521 tokens < 8192.
- Inputs as private Kaggle dataset `lllll188/verp-sft669-dpo-inputs-nov24` (status ready): flat layout with dev/train pairs, pair-report.json, dpo_final669.py, and SFT-669 adapter archive (adapter weights 965b3095... verified). Upload used the proven Cloud Storage upload endpoint (`storage.googleapis.com`), since the generic `www.googleapis.com` upload endpoint times out (see 2026-11-21 note).
- Kaggle kernel pushed: `lllll188/verp-dpo-final-669` v1, accelerator NvidiaTeslaT4, 3600s timeout, source `kaggle-kernel/dpo-final669/{verp-dpo-final669.ipynb,kernel-metadata.json}`. The notebook installs the same transformers fork as the SFT run (`...transformers.git@7ea2320c...`), resolves the auto-extracted adapter dir (verp-full-sft-final-669/adapter), downloads the raw base if not cached, runs DPO with a 1500s deadline, and zips adapter + train_summary + log into dpo-evidence.zip. A background monitor polls status every 30s to `kaggle-out/dpo-final669-status.log` and downloads output to `kaggle-out/dpo-final669-v1/` on a terminal state.
- Local six-task paired eval prepared: `local-wsl/eval_dpo_final669.py` (WSL verp-env python, CUDA OK, preflight PASS). It compares m0 (base + SFT-669 adapter 965b3095) vs a2 (base + SFT-669 + DPO adapter), using the identical historical panel (8107, 4128, 9316, 19430, 10077, 14141; seeds 20261121-26). Run after DPO adapter is downloaded. Gate: online strict-success/reward non-regression + dev margin up + chosen logp >= -0.1. No eval run yet; awaiting DPO output.
- Quota at push: GPU 3.64h remaining of 30h (week resets 2026-11-28). Kernel queued at 07:29Z.

### SFT-669 DPO run result (2026-11-24)

- Launched via Kaggle **Draft Session** in notebook `lllll188/verp-dpo-final-669` (batch kernel push sat QUEUED then CANCEL_ACKNOWLEDGED with no GPU use; the interactive Draft Session was the correct path). GPU T4 x2 attached; cell ran to `DPO_EXIT 0` / `DPO_NOTEBOOK_EXIT 0`.
- DPO `accepted: true`, stop `max_epochs`, 2 epochs x 12 steps, peak 7.60 GiB. Final: train_loss 0.68863, dev mean_margin 0.23321, margin_delta +0.06901, wins 10 (initial 9), win_flips 1, chosen_logp_delta -0.00362 (no collapse), rejected_logp_delta -0.07263. Base adapter verified SFT-669 (965b3095...). Frozen config beta 0.1/lr 5e-6/seed 20261124 as planned.
- Evidence retrieved via a helper cell that uploaded `/kaggle/working/verp-dpo-final669/dpo-evidence.zip` to dataset `lllll188/verp-dpo-evidence-nov24`; downloaded and unzipped to `kaggle-out/dpo-final669-evidence/`. SHA256SUMS match (dpo.log 6abdb271..., train_summary.json 50190859...). DPO adapter weights `75377f13...`, config `fdc51dc2...`. Notebook cell EVIDENCE hash 956d8144... was for the zip in-session.
- Six-task paired local NF4 eval prepared in `local-wsl/eval_dpo_final669.py` (preflight PASS with the real DPO adapter). It compares m0 (base+SFT-669) vs a2 (base+SFT-669+DPO) on the identical historical panel (8107,4128,9316,19430,10077,14141; seeds 20261121-26) and scores the 11 dev pairs. Running to `arms/grpo/dpo-final669-online/` (log `arms/grpo/dpo-final669-online.log`); result pending.

### SFT-669 DPO online eval result (2026-11-24)

- `arms/grpo/dpo-final669-online/result.json` (eval log `arms/grpo/dpo-final669-online.log`, 14 min local RTX 3060 NF4). All three gate conditions PASS.
- Online six tasks (m0 vs a2): strict success **4/6 vs 4/6** (no regression), mean final reward **0.5274 -> 0.6392** (+0.1118); task 14141 improved -0.65 -> +0.0208, the other five identical. Both arms 6/6 valid Reward v3 terminals.
- Dev pairs (11): mean margin 0.16416 -> 0.23308 (delta +0.06892), wins 9 -> 10, win_flips 1, chosen logp delta -0.00369 (no collapse).
- Verdict: unlike the earlier 45-step DPO smoke (dev margin up but online 4/6->2/6, reward 0.6583->0.1667, chosen logp collapse, no tool actions), this run on the audited 12/11 replay-verified pairs with the FP32-NF4 runner and chosen-logp guard **passes both the offline pair gate and the online six-task gate**. DPO adapter retained at `kaggle-out/dpo-final669-evidence/adapter` (weights 75377f13...). No RSI augmentation was needed.
