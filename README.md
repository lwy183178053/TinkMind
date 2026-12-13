<div align="center">

![LoopMind Banner](assets/loopmind_banner.svg)

# LoopMind · 灵环 (`LoopMind-1.3B`)

**循环深度 × 静态条件记忆 × 细粒度 MoE —— 面向消费级显卡的纯全参开源推理小模型**

<p>
  <a href="https://github.com/lwy183178053/LoopMind"><img src="https://img.shields.io/badge/GitHub-LoopMind-181717?style=flat-square&logo=github" alt="GitHub"></a>
  <a href="https://www.modelscope.cn/datasets/AppleIsMyName/loopmind-datasets"><img src="https://img.shields.io/badge/ModelScope-Datasets-624aff?style=flat-square" alt="ModelScope Datasets"></a>
  <a href="https://huggingface.co/applewen/loopmind-ckpts"><img src="https://img.shields.io/badge/HuggingFace-Checkpoints-ffd21e?style=flat-square&logo=huggingface&logoColor=000" alt="HuggingFace Checkpoints"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3b82f6?style=flat-square" alt="License: Apache-2.0"></a>
</p>
<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python: 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c?style=flat-square" alt="PyTorch: 2.5+">
  <img src="https://img.shields.io/badge/Params-1.30B%20(371M%20Active)-10b981?style=flat-square" alt="Params: 1.30B (371M Active)">
  <img src="https://img.shields.io/badge/Context-64K%20%E2%86%92%20128K%20YaRN-8b5cf6?style=flat-square" alt="Context: 64K to 128K YaRN">
  <img src="https://img.shields.io/badge/Full--Param-Zero%20LoRA%2FPEFT-f59e0b?style=flat-square" alt="Full-Param: Zero LoRA/PEFT">
</p>

<p>
  <a href="#overview">✨ 项目概览</a> ·
  <a href="#hub">🌐 开源生态与进度</a> ·
  <a href="#benchmarks">📊 评测基准</a> ·
  <a href="#architecture">🧠 核心架构</a> ·
  <a href="#specs">📦 模型规格</a> ·
  <a href="#quickstart">🚀 快速上手</a> ·
  <a href="#structure">📁 项目结构</a> ·
  <a href="#roadmap">🛣️ 路线图</a> ·
  <a href="#faq">❓ FAQ</a>
</p>

</div>

---

<a id="overview"></a>
## ✨ 为什么做 LoopMind？

在单张消费级显卡（如 **RTX 5070 12 GB**）上，一个 **1.3B** 级别的小模型能否同时兼顾**深度逻辑推理、原生 64K–128K 长上下文、工具调用与低显存实时响应**？

传统 Dense 小模型把浅层词法记忆、中层知识检索与深层推理全部压缩在同一批静态层里，参数少则深度不足、参数多则显存受限。**LoopMind（灵环）** 从零构建了一套**三轴稀疏协同架构**与**全链路纯全参训练/推理框架**，探索小参数量下的推理能力上限：

- **条件深度（Loop-Recurrent + MGAH + AttnRes）**：采用 **`2 : 8 : 2 × 3 轮`** 循环拓扑（`12` 物理层 → 等效 `12 / 20 / 28` 层），以 **Kimi AttnRes** 纵向深度注意力聚合多轮隐状态，并结合 **MGAH（Memory-Guided Adaptive Halting）** 实现「简单词 1 轮快答、难题 3 轮深思」。
- **条件记忆（Mini-Engram）**：在 Prelude 中插入 `O(1)` 复杂度 `2/3-gram` 双哈希查表模块（`~405M` 参数）与因果 `Conv1d`，卸载浅层词法/短语重建开销，释放循环核心算力。
- **条件宽度（Fine-Grained MoE + 高性能算子）**：`1` 个共享专家 + `16` 个路由专家 Top-2（DeepSeek-V3 无辅助损失动态偏置），单轮激活仅 **`371.3M`**；训练与推理支持原生零填充 **`F.grouped_mm`** 分组矩阵乘（自动回退融合 `torch.bmm`）、原生融合 **GQA Flash/cuDNN SDPA**、**Chunked CE** 与 **Loop-0 KV 复用**（`2.3×` KV 显存节省），全路径兼容 `torch.compile` 与 CUDA Graph 解码。
- **100% 纯全量参数闭环（零 LoRA/PEFT）**：完整覆盖 **Stage 1 预训练（1A → 1B → 1C 64K） → Stage 2 全量 SFT（16K） → Stage 3 全量 GRPO/RLVR → Stage 4 全量 DPO/SimPO**，并配套零 CDN 本地 WebUI、OpenAI 兼容流式 `reasoning_content` + `tool_calls` API、EvalScope 一键评测与零 `myllm` 依赖的 HuggingFace `AutoModelForCausalLM` 独立导出器。

> **唯一正式 V1 版本**：**`LoopMind-1.3B`**（`meta` 设备实测精确去重参数 **`1,302,395,957`**），所有模型架构、训练/续训引擎、推理加速、OpenAI 流式服务与独立 HF 导出器均已覆盖离线单元测试验证。

---

<a id="hub"></a>
## 🌐 开源生态与当前进度

### 资源导航

| 资源 | 仓库链接 | 说明 |
| :--- | :--- | :--- |
| **代码仓库 (GitHub)** | [`lwy183178053/LoopMind`](https://github.com/lwy183178053/LoopMind) | 完整模型架构、纯全参四阶段训练器、数据管道、WebUI/OpenAI 服务、EvalScope 脚本与 HF 导出器 |
| **开源数据集 (ModelScope)** | [`AppleIsMyName/loopmind-datasets`](https://www.modelscope.cn/datasets/AppleIsMyName/loopmind-datasets) | 中英双语 Zstd Parquet 语料（`pretrain/*`、`posttrain/{sft,dpo,rl}`）与 `49,152` BPE 分词器（`tokenizers/bpe_49k`） |
| **模型权重 (HuggingFace)** | [`applewen/loopmind-ckpts`](https://huggingface.co/applewen/loopmind-ckpts) | `LoopMind-1.3B` 各阶段全量参数权重（Stage 1 Base / Stage 2–4 Instruct，随训练完成持续发布） |
| **预编译训练缓存 (HuggingFace)** | [`applewen/loopmind-datasets`](https://huggingface.co/datasets/applewen/loopmind-datasets) | 面向高速训练的 `compiled/bpe_49k/` 二进制分桶（`runs_u32`）与预分词后训练缓存 |

### 项目状态透明表

> 本项目严格坚持**工程透明、绝不虚构任何未完成阶段的评测分数**：

| 模块 / 里程碑 | 状态 | 说明 |
| :--- | :---: | :--- |
| **核心架构与推理加速引擎** | ✅ 已完成 | `MyLLMLoopMoE`（`2:8:2 × 3`、Mini-Engram、MGAH、AttnRes、Loop-0 KV 复用、YaRN `2×→128K`、原生 `F.grouped_mm` MoE、原生 GQA SDPA、Chunked CE、CUDA Graph） |
| **数据工程与一致性审计** | ✅ 已完成 | `49,152` BPE 词表、中英预训练与后训练洁净语料（严格因果对齐 `bad_align == 0`、零模板 `<think>` 填充） |
| **纯全参四阶段训练流水线** | ✅ 已完成 | Stage 1 Pretrain、Stage 2 Full SFT（16K 动态 Token Budget）、Stage 3 Full GRPO/RLVR（`generate_group` 并行静态 KV）、Stage 4 Full DPO/SimPO |
| **服务部署、评测与 HF 导出** | ✅ 已完成 | 零 CDN WebUI（`web/`）、OpenAI `/v1/chat/completions`（流式 `reasoning_content` + `tool_calls`）、EvalScope 脚本、独立 HF `AutoModelForCausalLM` 导出器 |
| **Stage 1 预训练（1A → 1B → 1C 64K）** | 🔄 进行中 | 持续推进 `LoopMind-1.3B` 底座全量预训练与 64K WSD 退火 |
| **Stage 2–4 全参后训练 & 客观评测** | ⏳ 待接力 | 底座完成后依次执行全参 SFT → GRPO → DPO，并在统一 EvalScope 协议下公布全部客观评测分数 |

---

<a id="benchmarks"></a>
## 📊 评测基准（结果预留 · Benchmark Evaluation Pending）

> **诚实声明**：当前 `LoopMind-1.3B` 仍处于训练推进阶段，以下全部评测表格**预留用于训练完成后的统一真实测试**，现阶段均标注为 `TBD`（待实测），绝不预先填写估计值或虚构分数。全部客观基准将在训练完成后基于 [`scripts/eval_evalscope.py`](scripts/eval_evalscope.py)（统一 EvalScope / OpenAI API 确定性贪心解码 `temperature=0.0`）一次跑齐并公开日志。

### 1. `LoopMind-1.3B` 四阶段能力演进（Stage 1C → Stage 4）

| 评测维度 | 基准 (Benchmark) | 评测协议 | Base (Stage 1C) | SFT (Stage 2) | GRPO (Stage 3) | Final DPO (Stage 4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **中文通用知识** | **C-Eval** | 5-shot (Acc) | TBD | TBD | TBD | TBD |
| **中文通用知识** | **CMMLU** | 5-shot (Acc) | TBD | TBD | TBD | TBD |
| **英文通用知识** | **MMLU** | 5-shot (Acc) | TBD | TBD | TBD | TBD |
| **常识与科学推理** | **ARC-C** | 0-shot (Acc) | TBD | TBD | TBD | TBD |
| **常识与语言理解** | **HellaSwag** | 0-shot (Acc) | TBD | TBD | TBD | TBD |
| **数学推理** | **GSM8K** | 4-shot (EM) | TBD | TBD | TBD | TBD |
| **高阶数学推理** | **MATH-500** | 0-shot (EM) | TBD | TBD | TBD | TBD |
| **代码生成** | **HumanEval** | 0-shot (Pass@1) | TBD | TBD | TBD | TBD |
| **代码生成** | **MBPP** | 0-shot (Pass@1) | TBD | TBD | TBD | TBD |
| **指令遵循** | **IFEval** | 0-shot (Prompt Strict) | — | TBD | TBD | TBD |
| **函数与工具调用** | **BFCL v3** | 0-shot (Overall) | — | TBD | TBD | TBD |
| **长上下文检索** | **NIAH (64K Native / 128K YaRN)** | 0-shot (Recall) | TBD | TBD | TBD | TBD |

### 2. 同量级小模型 & 等 Token 横向对比（统一评测框架复测预留）

| 模型 (Model) | 总参 / 激活参 | 上下文窗口 | C-Eval | CMMLU | MMLU | GSM8K | MATH-500 | HumanEval | MBPP | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`LoopMind-1.3B` (Low · `0.55`)** | `1.30B / 371M–738M` | `64K → 128K` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 1~2 轮自适应快答档 |
| **`LoopMind-1.3B` (Medium · `0.78`)** | `1.30B / 371M–738M` | `64K → 128K` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 1~3 轮默认自适应均衡档 |
| **`LoopMind-1.3B` (High · `0.92`)** | `1.30B / 371M–738M` | `64K → 128K` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 偏重 3 轮全深度推理档 |
| `Qwen2.5-1.5B-Instruct` *(Ref)* | `1.54B / 1.54B` | `32K` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 同协议复测参考基线 |
| `SmolLM2-1.7B-Instruct` *(Ref)* | `1.71B / 1.71B` | `8K` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 同协议复测参考基线 |
| `Dense-1.3B Baseline` *(Iso-Token Ref)* | `~1.30B Dense` | `4K–64K` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | 等参 / 等 Token 对照预留 |

### 3. MGAH 测试时计算帕累托与消费级显卡实测效率（RTX 5070 12 GB）

| 推理预设 (Preset) | 早停阈值 (`threshold`) | 最大输出 | 平均循环轮数 (`Avg Loops`) | 综合推理均分 | 本地解码速度 (`tok/s`) | 峰值显存 (`BF16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Low（快速响应）** | `0.55` | `4K` | TBD | TBD | TBD | TBD |
| **Medium（均衡默认）** | `0.78` | `8K` | TBD | TBD | TBD | TBD |
| **High（深度推理）** | `0.92` | `16K` | TBD | TBD | TBD | TBD |

<details>
<summary><b>🧪 评测复现命令（EvalScope 一键运行）</b></summary>

```powershell
# 安装评测依赖
pip install -e ".[eval]"

# 1) 核心综合套件（C-Eval / CMMLU / MMLU / ARC-C / HellaSwag / WinoGrande / GSM8K / IFEval）
python scripts/eval_evalscope.py `
  --config configs/default.yaml `
  --checkpoint checkpoints/stage4/final `
  --preset full `
  --few-shot 5 `
  --max-tokens 2048 `
  --threshold 0.78

# 2) 0-shot 数学、代码与工具调用专项（MATH-500 / HumanEval / MBPP / BFCL v3）
python scripts/eval_evalscope.py `
  --config configs/default.yaml `
  --checkpoint checkpoints/stage4/final `
  --datasets math_500 humaneval mbpp bfcl_v3 `
  --few-shot 0 `
  --max-tokens 4096 `
  --threshold 0.78
```

> 注：NIAH（64K 原生 / 128K `YaRN 2×`）长上下文大海捞针测试将使用统一长文探针脚本单独复测并附完整热力图。

</details>

---

<a id="architecture"></a>
## 🧠 核心架构与技术亮点

### 1. 三轴协同 Loop-Recurrent MoE 架构

![LoopMind Architecture](assets/loopmind_architecture.svg)

`LoopMind-1.3B` 采用 **`Prelude Layer 0 → Mini-Engram → Prelude Layer 1 → Shared Core (8L MoE × 3 Loops) → Coda (2L Dense)`** 的三明治循环拓扑：

- **Mini-Engram 静态条件记忆**：插在 Prelude 第 0 层与第 1 层之间，以 `2/3-gram` 双哈希查表（`2 × 524,288 × 384`）+ 上下文门控 `α` + 因果 `Conv1d(k=4)` 注入短语与事实记忆，并向 `ExitGate` 导出 `.detach()` 置信度信号 `(α, ρ)`，彻底防止早停 KL 梯度污染记忆表。
- **GQA 3:1 + QK-Norm + Gated Attention**：`12Q / 4KV`（`head_dim=128`），输出端加入 `g_proj` + `sigmoid` 门控与 `QK-Norm`，原生兼容 FlashAttention-2 / cuDNN SDPA（支持自动探测 `enable_gqa=True` 原生融合路径，消除 3× K/V 拷贝），有效抑制深循环与 64K 长序列下的注意力尖峰。
- **三明治双 RMSNorm + Token 级门控 + Kimi AttnRes**：Core 内 8 层在 3 轮间共享主体权重，每轮配备极轻量独立 Pre/Post RMSNorm、Token 级写入门控（`g_a / g_m`）与独立 Router（总控参占比仅 `0.02%`）；轮间通过 **Kimi AttnRes** 沿深度轴对历史快照 `H_0 .. H_r` 做归一化加权聚合，同时在全部 8 层 Core 复用 Loop 0 的 KV Cache（较 28 层独立模型节省 **`2.3×`** KV 显存）。
- **高性能细粒度 MoE 派发**：`1` 个共享专家（`1024`）+ `16` 个路由专家 Top-2（`1024`），结合 DeepSeek-V3 无辅助损失动态偏置（`gamma=0.001`）；CUDA 训练/推理自动优选零填充、零同步原生 **`F.grouped_mm`** 分组 GEMM（并配融合 `torch.bmm` 与稀疏回退），结合预探测硬件开关与 `torch.compile` SwiGLU / Chunked CE 融合，显著降低显存峰值与 GPU-CPU 同步开销。

<details>
<summary><b>🔬 点击展开：LoopMind-1.3B 逐块内部微架构详解图（Sandwich RMSNorm · 双残差 · AttnRes 纵向注意力全拆解）</b></summary>

<br>

![LoopMind Detailed Micro-Architecture](assets/loopmind_detailed_blocks.svg)

</details>

---

### 2. MGAH 记忆引导自适应早停（简单词快答、难题深思）

![MGAH Adaptive Thinking](assets/loopmind_mgah_thinking.svg)

传统循环模型对所有 Token 施加统一几何退出先验，容易造成「虚词过度计算、难推演词过早退出」。**MGAH（Memory-Guided Adaptive Halting）** 将 Mini-Engram 的脱敏命中置信度 `mem_conf = sigmoid(z)`（由 `raw_score = α · ρ` 经训练期 EMA 标准化得到，并在 SFT/GRPO/DPO/推理阶段冻结）直接注入 `ExitGate` 并动态插值双先验：

- **高 `mem_conf`（高频词、固定搭配、事实短语）** → 拉向 `mgah_fast_prior = [0.70, 0.22, 0.08]`，鼓励在 Loop 1（`12L`）提前退出。
- **低 `mem_conf`（多步数学推导、代码逻辑、复杂推理）** → 拉向 `mgah_deep_prior = [0.15, 0.30, 0.55]`，分配 Loop 2–3（`20L–28L`）持续精炼。

> **原型验证记录（早期 4-Loop 原型遥测，区别于当前 `LoopMind-1.3B` 3-Loop 正式配置）**：在早期 4-Loop 原型实验中，切入 Phase B 后 `mgah_exit_corr` 从 `-0.025 → -0.046` 迅速收敛至 **`-0.366 → -0.416`**，同时 4-Loop `per_loop_ce` 呈现 **`[3.277, 3.019, 2.968, 2.965]`** 单调递减，验证了「记忆命中越高、退出越早」的负相关难度分流机制。当前正式 3-Loop `LoopMind-1.3B` 在 Stage 1A 固定 `active_loops=1` 提速打底，在 Stage 1B 无缝解锁 `3 轮 + MGAH`。

---

### 3. 精确参数账本与 RTX 5070 12 GB 显存预算

![Params and VRAM Budget](assets/loopmind_vram_params.svg)

`LoopMind-1.3B` 在 `meta` 设备上实测精确去重参数量为 **`1,302,395,957`**（BF16 权重文件 `2.43 GiB`）：

| 组件模块 | 精确参数量 | 占比 | 设计说明 |
| :--- | ---: | :---: | :--- |
| **Core MoE (`8L`)** | `642,318,336` | `49.32%` | `1` 共享专家 + `16` 路由专家 Top-2（每专家 `d_ff=1024`） |
| **Mini-Engram** | `405,023,232` | `31.10%` | `2 × 524,288 × 384` 双哈希记忆表 + 投影与因果 `Conv1d(k=4)` |
| **Tied Embeddings** | `75,497,472` | `5.80%` | `49,152 × 1,536` 输入嵌入与 LM Head 权值共享 |
| **Core Attention (`8L`)** | `69,208,064` | `5.31%` | `12Q / 4KV` (`head_dim=128`) + QK-Norm + Gated Attention |
| **Prelude (`2L Dense`)** | `55,056,896` | `4.23%` | 入口 2 层 Dense Block（`d_ff=4096`），中间插入 Mini-Engram |
| **Coda (`2L Dense`)** | `55,056,896` | `4.23%` | 出口 2 层 Dense Block（`d_ff=4096`），解码隐状态回语言空间 |
| **Controls / Norms / ExitGate / AttnRes** | `235,061` | `0.02%` | 跨轮独立 Pre/Post RMSNorm、门控 `g_a / g_m`、Router 与 `depth_queries` |
| **合计（去重精确总参）** | **`1,302,395,957`** | **`100.00%`** | 单轮激活 **`371.3M`** · 三轮等效激活 **`737.8M`** |

得益于 `371.3M` 单轮激活与 `Loop-0` KV 复用，在本地 **RTX 5070 12 GB** 上纯权重推理仅需 **`~2.6 GB`**，原生 **`64K`** 上下文约 **`~4.1 GB`**，开启 **`YaRN 2×` `128K`** 外推也仅约 **`~5.6 GB`**。

---

### 4. 100% 纯全量参数四阶段训练流水线（零 LoRA/PEFT）

![4-Stage Training Pipeline](assets/loopmind_pipeline.svg)

`LoopMind-1.3B` 从预训练到对齐全链路坚持 **100% 纯全量参数解冻训练（无 LoRA/PEFT）**，避免低秩适配割裂 Mini-Engram、循环门控与 MoE 路由的联合协同：

1. **Stage 1 全量预训练（1A → 1B → 1C，原生 `64K` WSD 退火）**：
   - **Stage 1A（`4K`, `active_loops=1`）**：`0 → 10B` tokens（`38,150` 步），全 12 物理层直通高速建立底座语义与 Engram 记忆表，同时完整保留 3 轮参数槽位实现零改动无缝接力。
   - **Stage 1B（`4K`, `3-Loop + MGAH`）**：`10B → 18B` tokens，加载 Stage 1A 权重并解锁 `3` 轮循环与 MGAH 自适应退出，在 **`68,647`** 步精确保存 `stable_end` 快照（`round(83,920 × 0.818)`）。
   - **Stage 1C（原生 `64K` WSD 退火）**：`18B → 22B` tokens（`68,647 → 83,920` 步），切换 `rope_theta = 2,000,000.0` 进行长文退火，推理侧通过 `YaRN 2×` 免训外推至 `128K (131,072)`。
2. **Stage 2 全量 SFT（`16K`）**：采用长度分桶动态 Token 预算打包与 `8%` 预训练回放，融合高比例真实长思考链（零模板 `<think>` 填充）、多轮跨话题对话、4K–16K 长文与内置三工具交互；训练器内置守卫强制禁用 `use_flash_causal_only` 以严格执行 4D 变长与文档隔离掩码。
3. **Stage 3 全量 GRPO / RLVR**：面向数学精确匹配、隔离 Python 单元测试与工具调用确定性规则奖励的强化学习；通过 `generate_group()` 共享 Prompt Prefill 与 `G=4` 并行静态 KV 解码大幅提升 Rollout 吞吐。
4. **Stage 4 全量 DPO / SimPO（`4K`）**：支持冻结 BF16 参考模型 DPO 与 `--simpo` 免参考模式，针对多轮防串台、工具结果忠实遵循与自然表达风格完成最终偏好对齐。

---

<a id="specs"></a>
## 📦 `LoopMind-1.3B` 核心规格卡（Model Card）

| 规格项 | **`LoopMind-1.3B`（唯一正式 V1）** |
| :--- | :--- |
| **精确总参 / 激活参** | **`1,302,395,957`（`1.30B`）** · 单轮激活 **`371.3M`** · 三轮等效激活 **`737.8M`**（BF16 `2.43 GiB`） |
| **循环拓扑与深度** | `Prelude 2L (含 Mini-Engram) + Core 8L MoE × 3 Loops + Coda 2L`（12 物理层 / `12 · 20 · 28` 等效层） |
| **隐藏维与注意力** | `d_model=1536`, `12Q / 4KV` (`head_dim=128`), `QK-Norm` + **Gated Attention** + **Kimi AttnRes** |
| **FFN / MoE / Engram** | Dense `d_ff=4096`；Core MoE `1 共享 (1024) + 16 路由 Top-2 (1024)`；Mini-Engram `524,288 × 384` |
| **优化器与初始化** | `MuonAdamW`（2D 主干矩阵走 Muon，嵌入/Norm/偏置走 AdamW，`engram_lr_mult=4.0`），`mup_depth_scaled` |
| **词表设计** | **`49,152`** Byte-Level BPE（`0..7` 核心特殊词 + `49088..49151` 64 原子预留槽位，`tie_word_embeddings=true`） |
| **上下文与输出上限** | 原生 **`65,536 (64K)`**（`rope_theta=2,000,000.0`）→ `YaRN 2×` **`131,072 (128K)`**；输出预设 **`4K / 8K / 16K`** |
| **训练策略** | **100% 纯全量参数（零 LoRA/PEFT）**：Stage 1 Pretrain → Stage 2 Full SFT → Stage 3 Full GRPO → Stage 4 Full DPO |
| **核心工程特性** | `F.grouped_mm` / `torch.bmm` MoE、原生 GQA SDPA、Chunked CE、Loop-0 KV 复用、CUDA Graph、独立 HF 导出 |
| **服务与工具协议** | 零 CDN WebUI、OpenAI `/v1/chat/completions`（流式 `reasoning_content` + `tool_calls`）、内置 `web_search` / `get_current_time` / `calculator` |

> **特殊 Token 规划（`src/myllm/data/tokenizer.py`）**：`0..7` 固定为 `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|im_start|>`, `<|im_end|>`, `<|unk|>`, `<think>`, `</think>`；末尾 64 个预留原子槽位（`49088..49151`）覆盖 `<tool_call>` / `<tool_response>`、代码 FIM 与多模态/文档引用扩展符。

---

<a id="quickstart"></a>
## 🚀 快速上手（Quick Start）

### 1. 环境安装与离线单测验证

```bash
git clone https://github.com/lwy183178053/LoopMind.git
cd LoopMind
# 基础本地推理 / WebUI / 训练与离线单测依赖
pip install -e .
# 可选：云端数据集同步 (huggingface_hub / datasets) 或 EvalScope 评测
# pip install -e ".[cloud]"
# pip install -e ".[eval]"
```

```powershell
# Windows PowerShell 5.1 请使用 `;` 连接命令（勿用 `&&`）
# 离线 CPU 全量单元测试（自动跳过 CUDA 专项用例）
$env:CUDA_VISIBLE_DEVICES="-1"; python -m pytest -q -ra
```

### 2. 本地推理、零 CDN WebUI 与 OpenAI 兼容服务

```powershell
# 1) 启动零 CDN 本地 WebUI 与 OpenAI 兼容服务端 (http://127.0.0.1:8000；Windows 亦可双击 启动LoopMind.bat)
python scripts/serve_web.py --config configs/default.yaml --checkpoint checkpoints/stage4/final

# 2) CLI 命令行对话（--chat 默认 no_repeat_ngram_size=0 且 </think> 后重置防复读状态；raw 续写默认 4）
python scripts/infer_cli.py --config configs/default.yaml --checkpoint checkpoints/stage4/final --chat --device cuda
```

**使用标准 OpenAI Python SDK 流式获取思考过程（`reasoning_content`）与工具调用（`tool_calls`）**：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-dev")

stream = client.chat.completions.create(
    model="LoopMind-1.3B",
    messages=[{"role": "user", "content": "请计算 2026 年 12 月 10 日距离元旦还有几天，并简要推理。"}],
    tools=[
        {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Get current local date and time.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ],
    stream=True,
)

for chunk in stream:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if getattr(delta, "tool_calls", None):
        print(f"\n[ToolCall] {delta.tool_calls}")
    if delta.content:
        print(delta.content, end="", flush=True)
```

### 3. 导出零依赖 HuggingFace 格式（`AutoModelForCausalLM`）

`scripts/export_hf_model.py` 可将任意本地 Checkpoint 导出为完全自包含的标准 HuggingFace 模型目录（零 `myllm` 运行时依赖），并自动校验导出前后的 logits 数值对齐：

```powershell
python scripts/export_hf_model.py `
  --checkpoint checkpoints/stage4/final `
  --output exports/LoopMind-1.3B-HF `
  --dtype bfloat16 `
  --verify
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("exports/LoopMind-1.3B-HF")
model = AutoModelForCausalLM.from_pretrained(
    "exports/LoopMind-1.3B-HF",
    trust_remote_code=True,
    dtype=torch.bfloat16,
).cuda()

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "你好，介绍一下你自己"}],
    tokenize=False,
    add_generation_prompt=True,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=512)
print(tok.decode(out[0], skip_special_tokens=False))
```

### 4. 数据准备与纯全参四阶段训练（Stage 1 → 2 → 3 → 4）

> 完整数据构建与四阶段训练参数详见 [**doc/TRAINING_AND_DATA_WORKFLOW.md**](doc/TRAINING_AND_DATA_WORKFLOW.md) 与 [**doc/DATA_LAYOUT.md**](doc/DATA_LAYOUT.md)。

```powershell
# 1) 数据打包、一致性审计（bad_align == 0 & 词表边界 49,152）与预编译缓存同步
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_pretrain_buckets.py --buckets 0-4 --seq-len 4096 --out-root data
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/prepare_posttrain.py --out-dir data/posttrain --tokenizer-dir data/tokenizer
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/audit_datasets.py --strict
$env:CUDA_VISIBLE_DEVICES="-1"; python scripts/push_stage_datasets_hf.py --posttrain-dir data/posttrain --verify-remote

# 2) Stage 1 全量预训练（1A 4K 1-Loop -> 1B 4K 3-Loop+MGAH -> 1C 64K WSD 退火）
python scripts/train_pretrain.py --config configs/loopmind_1.3b_stage1a.yaml --resume auto --max-steps 38150
python scripts/train_pretrain.py --config configs/loopmind_1.3b_stage1b.yaml --resume checkpoints_1.3b_stage1a/stage1/step_038150 --reset-cursor --max-steps 68647
python scripts/train_pretrain.py --config configs/loopmind_1.3b_stage1c_64k.yaml --resume checkpoints_1.3b_stage1b/stage1/stable_end --reset-cursor

# 3) Stage 2 → Stage 3 → Stage 4 纯全参后训练（configs/loopmind_1.3b_posttrain.yaml，零 LoRA/PEFT）
python scripts/train_sft.py --config configs/loopmind_1.3b_posttrain.yaml --base-checkpoint checkpoints_1.3b_64k/stage1/final --resume auto
python scripts/train_grpo.py --config configs/loopmind_1.3b_posttrain.yaml --stage2-checkpoint checkpoints_1.3b_64k/stage2/final --resume auto
python scripts/train_dpo.py --config configs/loopmind_1.3b_posttrain.yaml --resume auto
```

---

<a id="structure"></a>
## 📁 项目结构、配置与数据映射

### 1. 目录结构

```text
LoopMind/
├── assets/          # 项目横幅、架构图、微架构详解图、MGAH 分流图、显存/参数图与训练流水线图
├── configs/         # LoopMind-1.3B V1 唯一正式配置与三档校准推理预设 (inference_presets.yaml)
├── doc/             # 数据布局总览 (DATA_LAYOUT.md)、标准训练手册与研究消融矩阵
├── scripts/         # 数据打包/审计/同步、四阶段训练、独立 HF 导出、本地服务与 EvalScope 评测
├── src/myllm/       # 模型架构、优化器、四阶段纯全参训练器、数据管道、OpenAI/WebUI 服务与独立 hf_export/
├── tests/           # 离线 CPU 单元测试与回归契约（建议设 $env:CUDA_VISIBLE_DEVICES="-1" 运行）
├── web/             # 零 CDN 本地单页 WebUI（Checkpoint 切换、折叠思考/工具卡片、三档思考预设）
└── 启动LoopMind.bat # Windows 一键启动本地 WebUI 与 OpenAI 兼容服务端入口
```

> **文档索引**：
> - 脚本与 CLI 速查：[**scripts/README.md**](scripts/README.md)
> - 数据目录与远端仓库映射：[**doc/DATA_LAYOUT.md**](doc/DATA_LAYOUT.md)（机器清单：[`data/DATASET_MAP.json`](data/DATASET_MAP.json)）
> - 数据构建与四阶段训练流程：[**doc/TRAINING_AND_DATA_WORKFLOW.md**](doc/TRAINING_AND_DATA_WORKFLOW.md)
> - 研究假设与消融矩阵：[**doc/research_plan_and_ablations.md**](doc/research_plan_and_ablations.md)

### 2. 配置文件索引

| 配置文件 | 适用阶段 | 核心职责 |
| :--- | :--- | :--- |
| [`configs/default.yaml`](configs/default.yaml) | 默认基线 | `LoopMind-1.3B` 通用本地推理、服务端与四阶段默认配置（`vocab=49152`） |
| [`configs/inference_presets.yaml`](configs/inference_presets.yaml) | 三档推理预设 | `Low (0.55 / 4K)` · `Medium (0.78 / 8K)` · `High (0.92 / 16K)` 自适应早停档位 |
| [`configs/loopmind_1.3b_stage1a.yaml`](configs/loopmind_1.3b_stage1a.yaml) | Stage 1A | `0 → 10B`（`4K`, `active_loops: 1`, `use_chunked_ce: true`, `use_flash_causal_only: true`） |
| [`configs/loopmind_1.3b_stage1b.yaml`](configs/loopmind_1.3b_stage1b.yaml) | Stage 1B | `10B → 18B`（`4K`, `3-Loop + MGAH`, `stable_end@68,647`） |
| [`configs/loopmind_1.3b_stage1c_64k.yaml`](configs/loopmind_1.3b_stage1c_64k.yaml) | Stage 1C | `18B → 22B`（原生 `64K` WSD 退火, `rope_theta: 2000000.0`, 推理支持 YaRN `2×→128K`） |
| [`configs/loopmind_1.3b_posttrain.yaml`](configs/loopmind_1.3b_posttrain.yaml) | Stage 2 / 3 / 4 | 全量 SFT (`16K`) + 全量 GRPO/RLVR + 全量 DPO/SimPO (`4K`)，强制 `use_flash_causal_only: false` |

### 3. 开源数据仓库映射

| 阶段 / 内容 | ModelScope 开源语料（[`AppleIsMyName/loopmind-datasets`](https://www.modelscope.cn/datasets/AppleIsMyName/loopmind-datasets)） | HF 预编译缓存（[`applewen/loopmind-datasets`](https://huggingface.co/datasets/applewen/loopmind-datasets)） |
| :--- | :--- | :--- |
| **分词器** | `tokenizers/bpe_49k/`（`49,152` BPE） | `tokenizers/bpe_49k/` |
| **Stage 1A / 1B / 1C 预训练** | `pretrain/{zh_web,en_web,code,math_stem,wiki_books}/*.parquet`（完整文档含 `char_len`） | `compiled/bpe_49k/pretrain/bucket_000..008`, `bucket_64k_000..001` |
| **Stage 2 (Full SFT)** | `posttrain/sft/*.parquet` | `compiled/bpe_49k/posttrain/sft_{train,val}.jsonl` |
| **Stage 3 (Full GRPO/RLVR)** | `posttrain/rl/*.parquet` | `compiled/bpe_49k/posttrain/grpo_{train,val}.jsonl` |
| **Stage 4 (Full DPO/SimPO)** | `posttrain/dpo/*.parquet` | `compiled/bpe_49k/posttrain/dpo_{train,val}.jsonl` |

---

<a id="roadmap"></a>
## 🛣️ 项目路线图（Roadmap）

- [x] 完成 `LoopMind-1.3B` 核心三轴架构（Loop-Recurrent + Mini-Engram + MGAH + Fine-Grained MoE + Kimi AttnRes）
- [x] 完成 `F.grouped_mm` 零填充 MoE 派发、原生融合 GQA SDPA、Chunked CE 与 CUDA Graph 推理加速优化
- [x] 完成纯全参四阶段训练引擎（Pretrain / Full SFT / Full GRPO / Full DPO）、零 CDN WebUI、OpenAI 流式 API 与独立 HF 导出器
- [x] 开源中英双语 Zstd Parquet 语料与 `49,152` BPE 词表至 ModelScope
- [ ] 完成 `LoopMind-1.3B` Stage 1A → 1B → 1C（原生 64K）底座预训练并开源 Base 权重
- [ ] 完成 Stage 2–4 纯全参后训练（SFT → GRPO → DPO）并开源 Instruct 权重与独立 HF 导出包
- [ ] 运行统一 EvalScope / NIAH 全套基准测试并更新本文档评测表格与测试时计算帕累托曲线

---

<a id="faq"></a>
## ❓ 常见问题（FAQ）

<details>
<summary><b>Q1：为什么全流程坚持「零 LoRA/PEFT」的纯全量参数训练？</b></summary>

`LoopMind-1.3B` 内部深度耦合了 **Mini-Engram 静态哈希记忆表 + 循环核心权重 + MGAH ExitGate + 细粒度 MoE 路由**。在 SFT、GRPO 与 DPO 阶段保持 100% 全量参数解冻，能够让词表、路由分布与自适应早停门控联合适配长思维链推理和工具调用协议。

</details>

<details>
<summary><b>Q2：ModelScope 开源语料如何支持 4K / 64K / 128K 不同上下文阶段？</b></summary>

[`AppleIsMyName/loopmind-datasets`](https://www.modelscope.cn/datasets/AppleIsMyName/loopmind-datasets) 以 Zstd Parquet 格式存储未截断原始文档并保留 `char_len` 字段：4K 阶段按 EOS 打包满块，64K 阶段直接按 `char_len` 筛选或上采样长书籍、论文与代码仓库文档，推理期再以 `YaRN 2×` 免训外推至 `128K`。

</details>

<details>
<summary><b>Q3：为什么 Stage 1B 精确止于 `68,647` 步保存 `stable_end`？</b></summary>

在固定 `83,920` 总预训练步数与 `pretrain_decay_start_ratio = 0.818` 的 WSD 调度下，`int(round(83,920 × 0.818)) = 68,647`。在 `4K` 的 Stage 1B 末尾恰好停于 `68,647` 步保存平台期末快照，确保不浪费任何退火步数，随后在 Stage 1C 的原生 `64K` 上从 `68,647` 步平滑余弦退火至 `83,920` 步。

</details>

<details>
<summary><b>Q4：为什么 SFT / GRPO / DPO 必须关闭 `use_flash_causal_only`？</b></summary>

`use_flash_causal_only: true` 面向 Stage 1 满块无 Padding 的纯因果预训练以获得最高 FlashAttention-2 吞吐；后训练阶段样本含变长 Padding 与跨样本 4D 隔离掩码，训练器会自动守卫并将 `use_flash_causal_only` 强制置为 `false`，确保注意力隔离与损失掩码严格正确。

</details>

---

## 📝 引用（Citation）

如果本项目对你的研究或工程实践有所启发，欢迎引用：

```bibtex
@misc{loopmind2026,
  title  = {LoopMind-1.3B: Loop-Recurrent MoE with Static Conditional Memory and Memory-Guided Adaptive Halting},
  author = {LoopMind Contributors},
  year   = {2026},
  url    = {https://github.com/lwy183178053/LoopMind}
}
```

## 🙏 致谢与开源协议

- **开源协议**：本项目基于 [**Apache-2.0 License**](LICENSE) 开源。
- **灵感与基石**：感谢开源社区在循环深度推理（Huginn / Ouro）、无辅助损失细粒度 MoE（DeepSeek-V3）、条件记忆（DeepSeek Engram）、深度残差（Kimi AttnRes）与轻量级开源实践（MiniMind）上的探索与启发。
