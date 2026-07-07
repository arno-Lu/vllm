# vLLM 项目 Code Wiki

## 目录

1. [项目概述](#1-项目概述)
2. [整体架构](#2-整体架构)
3. [核心模块详解](#3-核心模块详解)
4. [关键类与函数](#4-关键类与函数)
5. [依赖关系](#5-依赖关系)
6. [项目运行方式](#6-项目运行方式)
7. [配置系统](#7-配置系统)
8. [扩展与插件机制](#8-扩展与插件机制)

---

## 1. 项目概述

### 1.1 项目简介

vLLM 是一个高性能、内存高效的大语言模型（LLM）推理和服务引擎。最初由加州大学伯克利分校的 Sky Computing Lab 开发，现已发展成为拥有 2000 多名贡献者的活跃开源项目。

**核心特性：**

- **PagedAttention**：高效的注意力键值内存管理
- **连续批处理**：支持请求的连续批处理、分块预填充、前缀缓存
- **高性能**：支持 CUDA/HIP 图、量化优化、多种注意力内核
- **灵活易用**：与 Hugging Face 模型无缝集成，支持多种解码算法
- **分布式推理**：张量、流水线、数据、专家和上下文并行
- **多模态支持**：支持文本、图像、音频、视频等多种模态

### 1.2 项目定位

vLLM 定位为通用的 LLM 推理服务引擎，支持：
- 仅解码器 LLMs（如 Llama、Qwen、Gemma）
- 混合专家（MoE）LLMs（如 Mixtral、DeepSeek-V3）
- 混合注意力和状态空间模型（如 Mamba）
- 多模态模型（如 LLaVA、Qwen-VL、Pixtral）
- 嵌入和检索模型
- 奖励和分类模型

### 1.3 版本信息

当前版本：v1.x 架构（新一代引擎架构）
- 核心代码位于 `vllm/v1/` 目录
- 保留 v0 接口向后兼容
- 支持更灵活的调度和执行模型

---

## 2. 整体架构

### 2.1 架构分层

vLLM 采用分层架构设计，从顶层到底层依次为：

```
┌─────────────────────────────────────────────────────┐
│                  入口层 (Entrypoints)                │
│  LLM 类 / API Server / CLI / gRPC / OpenAI 兼容接口   │
├─────────────────────────────────────────────────────┤
│                  引擎层 (Engine)                     │
│  LLMEngine / EngineCore / 调度器 / 输出处理器        │
├─────────────────────────────────────────────────────┤
│                  执行层 (Executor)                   │
│  UniProc / MultiProc / Ray / 外部启动器              │
├─────────────────────────────────────────────────────┤
│                  工作层 (Worker)                     │
│  GPUWorker / CPUWorker / ModelRunner                │
├─────────────────────────────────────────────────────┤
│                  模型执行层 (Model Executor)          │
│  模型定义 / 层实现 / 量化 / 内核 / 模型加载器         │
└─────────────────────────────────────────────────────┘
```

### 2.2 核心数据流

```
用户请求 → 输入预处理 → 调度器 → KV Cache 管理 → 模型执行 → 采样 → 输出后处理 → 返回结果
```

### 2.3 主要目录结构

```
/workspace/vllm/
├── __init__.py              # 包入口，懒加载主要类
├── entrypoints/             # 各种入口点
│   ├── llm.py              # LLM 类（离线推理）
│   ├── openai/             # OpenAI 兼容 API 服务
│   ├── cli/                # 命令行工具
│   ├── grpc_server.py      # gRPC 服务
│   ├── speech_to_text/     # 语音转文字
│   └── ...
├── engine/                  # 引擎层（v0 兼容接口）
│   └── llm_engine.py       # LLMEngine 别名指向 v1
├── v1/                      # v1 新架构核心
│   ├── engine/             # 引擎核心
│   ├── core/               # 核心组件（调度、KV缓存等）
│   ├── executor/           # 执行器
│   ├── worker/             # 工作进程
│   ├── sample/             # 采样器
│   ├── attention/          # 注意力后端
│   ├── spec_decode/        # 推测解码
│   ├── kv_offload/         # KV 缓存卸载
│   ├── metrics/            # 指标系统
│   └── structured_output/  # 结构化输出
├── model_executor/          # 模型执行器
│   ├── models/             # 200+ 模型架构实现
│   ├── layers/             # 神经网络层实现
│   │   ├── quantization/   # 量化方案
│   │   └── ...
│   └── model_loader/       # 模型加载器
├── config/                  # 配置系统
│   ├── vllm.py             # VllmConfig 总配置
│   ├── model.py            # 模型配置
│   ├── scheduler.py        # 调度器配置
│   └── ...
├── multimodal/              # 多模态支持
│   ├── media/              # 媒体处理（图像/音频/视频）
│   └── processing/         # 多模态输入处理
├── lora/                    # LoRA 支持
├── distributed/             # 分布式通信
├── platforms/               # 硬件平台抽象
│   ├── cuda.py
│   ├── rocm.py
│   ├── cpu.py
│   ├── tpu.py
│   └── xpu.py
├── kernels/                 # 自定义内核
├── tokenizers/              # 分词器抽象
├── renderers/               # 渲染器（输入/输出处理）
├── tool_parsers/            # 工具调用解析
├── reasoning/               # 推理内容解析
├── plugins/                 # 插件系统
└── utils/                   # 工具函数
```

---

## 3. 核心模块详解

### 3.1 入口层 (Entrypoints)

#### 3.1.1 LLM 类

**位置**：[vllm/entrypoints/llm.py](file:///workspace/vllm/entrypoints/llm.py)

`LLM` 类是 vLLM 离线推理的主要入口点，提供了简单易用的接口。

**主要功能：**
- 封装了完整的推理流程（分词 → 模型推理 → 去分词）
- 支持批量处理多个 prompt
- 支持多种采样参数
- 支持 LoRA 适配器
- 集成了池化、波束搜索等扩展功能

**继承关系：**
```
LLM
├── BeamSearchOfflineMixin    # 波束搜索
├── PoolingOfflineMixin       # 池化（嵌入/分类/评分）
└── OfflineInferenceMixin     # 离线推理基础功能
```

#### 3.1.2 OpenAI 兼容 API

**位置**：[vllm/entrypoints/openai/](file:///workspace/vllm/entrypoints/openai/)

提供与 OpenAI API 兼容的 HTTP 服务接口，支持：
- 聊天补全（Chat Completions）
- 文本补全（Completions）
- 响应 API（Responses）
- 模型列表
- 批处理

基于 FastAPI 框架构建，支持异步处理和流式输出。

#### 3.1.3 其他入口点

- **gRPC 服务**：[vllm/entrypoints/grpc_server.py](file:///workspace/vllm/entrypoints/grpc_server.py)
- **CLI 工具**：[vllm/entrypoints/cli/](file:///workspace/vllm/entrypoints/cli/)
- **Anthropic 兼容 API**：[vllm/entrypoints/anthropic/](file:///workspace/vllm/entrypoints/anthropic/)
- **语音转文字**：[vllm/entrypoints/speech_to_text/](file:///workspace/vllm/entrypoints/speech_to_text/)

### 3.2 引擎层 (Engine)

#### 3.2.1 LLMEngine

**位置**：[vllm/v1/engine/llm_engine.py](file:///workspace/vllm/v1/engine/llm_engine.py)

`LLMEngine` 是 vLLM 推理引擎的核心类，负责协调整个推理流程。

**核心组件：**
- `input_processor`：输入处理器，将引擎输入转换为引擎核心请求
- `engine_core`：引擎核心，处理调度和模型执行
- `output_processor`：输出处理器，将模型输出转换为请求输出
- `renderer`：渲染器，处理分词/去分词
- `logger_manager`：统计日志管理器

**关键方法：**
- `from_vllm_config()`：从配置创建引擎实例
- `add_request()`：添加推理请求
- `step()`：执行一步推理
- `abort()`：中止请求

#### 3.2.2 EngineCore

**位置**：[vllm/v1/engine/core.py](file:///workspace/vllm/v1/engine/core.py)

`EngineCore` 是引擎的内部循环核心，负责：
- 管理请求生命周期
- 协调调度器和执行器
- 处理分布式配置变更
- 管理结构化输出

**支持的运行模式：**
- 单进程模式（同进程内运行）
- 多进程模式（独立进程，通过 ZMQ + Tensor IPC 通信）

#### 3.2.3 调度器 (Scheduler)

**位置**：[vllm/v1/core/sched/scheduler.py](file:///workspace/vllm/v1/core/sched/scheduler.py)

调度器是 vLLM 高性能的关键组件，负责：
- 请求队列管理
- KV 缓存块分配
- 批处理决策（哪些请求在同一批次执行）
- 前缀缓存管理
- 调度策略（FCFS、优先级等）

**调度策略**：
- FCFS（先来先服务）
- 优先级调度
- 支持动态批处理

### 3.3 执行层 (Executor)

#### 3.3.1 Executor 抽象基类

**位置**：[vllm/v1/executor/abstract.py](file:///workspace/vllm/v1/executor/abstract.py)

`Executor` 是执行器的抽象基类，定义了模型执行的接口。

**主要实现：**

| 执行器 | 位置 | 适用场景 |
|--------|------|----------|
| `UniProcExecutor` | [uniproc_executor.py](file:///workspace/vllm/v1/executor/uniproc_executor.py) | 单 GPU / 单进程 |
| `MultiprocExecutor` | [multiproc_executor.py](file:///workspace/vllm/v1/executor/multiproc_executor.py) | 单机多 GPU |
| `RayDistributedExecutor` | [ray_executor.py](file:///workspace/vllm/v1/executor/ray_executor.py) | 多机分布式（Ray） |
| `RayExecutorV2` | [ray_executor_v2.py](file:///workspace/vllm/v1/executor/ray_executor_v2.py) | 新一代 Ray 执行器 |
| `ExecutorWithExternalLauncher` | - | 外部启动器（如 torchrun） |

### 3.4 工作层 (Worker)

#### 3.4.1 WorkerBase

**位置**：[vllm/v1/worker/worker_base.py](file:///workspace/vllm/v1/worker/worker_base.py)

工作进程基类，负责：
- 加载和管理模型
- 执行模型前向传播
- 管理 CUDA 图
- 处理分布式通信

#### 3.4.2 GPUModelRunner

**位置**：[vllm/v1/worker/gpu_model_runner.py](file:///workspace/vllm/v1/worker/gpu_model_runner.py)

GPU 模型运行器，封装了：
- 模型执行逻辑
- KV 缓存操作
- 采样操作
- CUDA 图管理
- 分布式并行支持

### 3.5 采样器 (Sampler)

**位置**：[vllm/v1/sample/](file:///workspace/vllm/v1/sample/)

采样模块负责从模型输出的 logits 中生成下一个 token。

**核心组件：**
- `Sampler`：主采样器类
- `LogitsProcessor`：logits 处理器链
- `RejectionSampler`：拒绝采样（用于推测解码）

**支持的采样方法：**
- 贪心采样（Greedy）
- 随机采样（Top-k / Top-p / Temperature）
- 波束搜索（Beam Search）
- 惩罚机制（重复惩罚、频率惩罚等）

### 3.6 注意力后端 (Attention Backends)

**位置**：[vllm/v1/attention/](file:///workspace/vllm/v1/attention/)

vLLM 支持多种注意力后端，可根据硬件和模型自动选择：

| 后端 | 描述 |
|------|------|
| FlashAttention | 基于 FlashAttention 的高性能注意力 |
| FlashInfer | FlashInfer 库的注意力实现 |
| Triton Attention | Triton 实现的注意力内核 |
| MLA | 多维度注意力（支持 MoE / 稀疏注意力） |
| Flex Attention | PyTorch Flex Attention |
| CPU Attention | CPU 上的注意力实现 |
| ROCm Attention | AMD GPU 专用 |

**MLA 子后端**：
- FlashMLA
- FlashInfer MLA
- CUTLASS MLA
- Triton MLA

### 3.7 KV 缓存管理

**位置**：
- [vllm/v1/core/](file:///workspace/vllm/v1/core/) - KV 缓存管理器
- [vllm/v1/kv_offload/](file:///workspace/vllm/v1/kv_offload/) - KV 缓存卸载

**核心概念：**
- **PagedAttention**：将 KV 缓存分成固定大小的块（类似虚拟内存页）
- **块池（Block Pool）**：管理可用的 KV 缓存块
- **前缀缓存**：共享相同前缀的请求可以共享 KV 缓存块

**卸载支持：**
- CPU 卸载：将不活跃的 KV 缓存块换出到 CPU 内存
- 分层存储：支持多层存储（GPU → CPU → 磁盘）
- LRU / ARC 等替换策略

### 3.8 模型执行层 (Model Executor)

#### 3.8.1 模型注册中心

**位置**：[vllm/model_executor/models/registry.py](file:///workspace/vllm/model_executor/models/registry.py)

`ModelRegistry` 管理着 200+ 种模型架构的注册和查找。

**支持的模型类型：**
- 文本生成模型（Decoder-only）
- 混合专家模型（MoE）
- 多模态模型（Vision-Language）
- 嵌入/检索模型
- 语音模型
- 状态空间模型（Mamba 等）

**模型接口**：
- `SupportsMultiModal`：支持多模态输入
- `MixtureOfExperts`：混合专家
- `SupportsPP`：支持流水线并行
- `is_pooling_model`：池化模型

#### 3.8.2 层实现

**位置**：[vllm/model_executor/layers/](file:///workspace/vllm/model_executor/layers/)

关键层实现：
- `Attention` / `MLAAttention`：注意力层
- `ReplicatedLinear` / `MergedColumnParallelLinear` 等：并行线性层
- `FusedMoE`：融合的 MoE 层
- `RMSNorm` / `LayerNorm`：归一化层
- `RotaryEmbedding`：旋转位置编码

#### 3.8.3 量化方案

**位置**：[vllm/model_executor/layers/quantization/](file:///workspace/vllm/model_executor/layers/quantization/)

支持的量化方法：
- **FP8**：8 位浮点量化
- **INT8 / INT4**：整数量化
- **AWQ**：Activation-aware Weight Quantization
- **GPTQ**：Generative Pre-trained Transformer Quantization
- **Compressed Tensors**：压缩张量框架
- **ModelOpt**：NVIDIA ModelOpt
- **TorchAO**：PyTorch Architecture Optimization
- **Quark**：AMD Quark
- **MXFP4/MXFP8**：微缩格式浮点
- **NVFP4**：NVIDIA FP4 格式
- **在线量化**：运行时动态量化

### 3.9 分布式系统

**位置**：[vllm/distributed/](file:///workspace/vllm/distributed/)

**并行策略：**
- **张量并行（TP）**：将模型层切分到多个 GPU
- **流水线并行（PP）**：将模型层按阶段切分
- **数据并行（DP）**：多个副本处理不同数据
- **专家并行（EP）**：MoE 专家分布到不同设备
- **上下文并行（CP）**：序列维度并行

**通信后端：**
- NCCL（NVIDIA）
- RCCL（AMD）
- MPI
- 共享内存
- 自定义 All-Reduce

**高级特性：**
- 弹性专家并行（Elastic EP）
- KV 传输（KV Transfer）- 分离预填充和解码
- EC 传输（EC Transfer）
- 权重传输（Weight Transfer）

### 3.10 多模态支持

**位置**：[vllm/multimodal/](file:///workspace/vllm/multimodal/)

**支持的模态：**
- 图像（Image）
- 音频（Audio）
- 视频（Video）

**核心组件：**
- `MultiModalRegistry`：多模态注册表
- 媒体输入处理器
- 编码器预算管理
- 多模态缓存

---

## 4. 关键类与函数

### 4.1 配置类

#### VllmConfig

**位置**：[vllm/config/vllm.py](file:///workspace/vllm/config/vllm.py)

vLLM 的总配置类，聚合了所有子配置。

**子配置：**
- `ModelConfig`：模型配置
- `CacheConfig`：缓存配置
- `ParallelConfig`：并行配置
- `SchedulerConfig`：调度器配置
- `DeviceConfig`：设备配置
- `LoRAConfig`：LoRA 配置
- `QuantizationConfig`：量化配置
- `CompilationConfig`：编译配置
- `ObservabilityConfig`：可观测性配置
- ... 等 20+ 个子配置

**优化级别（OptimizationLevel）：**
- `O0`：无优化，快速启动
- `O1`：快速优化（Dynamo+Inductor + Piecewise CUDA Graph）
- `O2`：完全优化（Full + Piecewise CUDA Graph）
- `O3`：同 O2

### 4.2 核心类

#### LLMEngine 类

**关键方法：**

| 方法 | 描述 |
|------|------|
| `from_vllm_config()` | 从 VllmConfig 创建引擎 |
| `add_request(request_id, prompt, params)` | 添加推理请求 |
| `step()` | 执行一步推理，返回所有完成的请求输出 |
| `abort(request_id)` | 中止指定请求 |
| `get_model_config()` | 获取模型配置 |

#### SamplingParams

**位置**：[vllm/sampling_params.py](file:///workspace/vllm/sampling_params.py)

采样参数类，控制文本生成的行为。

**主要参数：**
- `n`：生成的序列数
- `best_of`：候选序列数（取最佳的 n 个）
- `presence_penalty` / `frequency_penalty`：惩罚项
- `temperature`：温度
- `top_p` / `top_k`：核采样参数
- `max_tokens`：最大生成 token 数
- `min_tokens`：最小生成 token 数
- `stop`：停止序列
- `logprobs`：返回 log 概率
- `skip_special_tokens`：是否跳过特殊 token
- `structured_output`：结构化输出配置

### 4.3 关键函数

#### 入口函数

- `LLM.generate()`：离线批量生成
- `AsyncLLMEngine.add_request()` / `step()`：异步引擎
- `vllm serve`：启动 API 服务

#### 工具函数

- `renderer_from_config()`：从配置创建渲染器
- `get_model_loader()`：获取模型加载器
- `get_executor_class()`：获取执行器类

---

## 5. 依赖关系

### 5.1 核心依赖

**位置**：[requirements/common.txt](file:///workspace/requirements/common.txt)

| 依赖 | 用途 |
|------|------|
| `torch` | PyTorch 深度学习框架 |
| `transformers` | HuggingFace 模型/分词器 |
| `tokenizers` | 快速分词器 |
| `fastapi` | API 服务框架 |
| `pydantic` | 数据验证 |
| `numpy` | 数值计算 |
| `safetensors` | 安全张量格式 |
| `xgrammar` / `outlines` / `guidance` | 结构化输出 |
| `pyzmq` | 进程间通信 |
| `msgspec` | 高性能序列化 |
| `opentelemetry-*` | 可观测性/追踪 |
| `prometheus-client` | 指标 |
| `ray` | 分布式执行（可选） |

### 5.2 平台特定依赖

- **CUDA**：[requirements/cuda.txt](file:///workspace/requirements/cuda.txt)
- **ROCm**：[requirements/rocm.txt](file:///workspace/requirements/rocm.txt)
- **CPU**：[requirements/cpu.txt](file:///workspace/requirements/cpu.txt)
- **TPU**：[requirements/tpu.txt](file:///workspace/requirements/tpu.txt)
- **XPU**：[requirements/xpu.txt](file:///workspace/requirements/xpu.txt)

### 5.3 开发/测试依赖

- **Lint**：[requirements/lint.txt](file:///workspace/requirements/lint.txt)
- **Dev**：[requirements/dev.txt](file:///workspace/requirements/dev.txt)

### 5.4 模块内部依赖

```
entrypoints/
    ↓
engine/ (LLMEngine)
    ↓
v1/engine/ (EngineCore)
    ↓
v1/core/ (Scheduler, KVCacheManager)
    ↓
v1/executor/ (Executor)
    ↓
v1/worker/ (Worker, ModelRunner)
    ↓
model_executor/ (Models, Layers, Quantization)
    ↓
distributed/ (通信层)
    ↓
platforms/ (硬件抽象)
```

---

## 6. 项目运行方式

### 6.1 安装

#### 使用 uv（推荐）

```bash
# 安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 创建虚拟环境
uv venv --python 3.12
source .venv/bin/activate

# 安装 vLLM
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
```

#### 使用 pip

```bash
pip install vllm
```

### 6.2 离线推理

#### Python API

```python
from vllm import LLM, SamplingParams

# 初始化 LLM
llm = LLM(model="meta-llama/Llama-2-7b-hf")

# 配置采样参数
sampling_params = SamplingParams(
    temperature=0.8,
    top_p=0.95,
    max_tokens=100,
)

# 生成文本
prompts = ["Hello, my name is", "The future of AI is"]
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated: {generated_text!r}")
```

### 6.3 API 服务

#### 启动 OpenAI 兼容服务

```bash
# 基本用法
vllm serve meta-llama/Llama-2-7b-hf

# 指定 GPU 数量
vllm serve meta-llama/Llama-2-7b-hf --tensor-parallel-size 2

# 指定端口
vllm serve meta-llama/Llama-2-7b-hf --port 8000

# 启用量化
vllm serve meta-llama/Llama-2-7b-hf --quantization awq
```

#### 调用 API

```bash
# 聊天补全
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-2-7b-hf",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# 文本补全
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-2-7b-hf",
    "prompt": "Hello, my name is"
  }'
```

### 6.4 分布式推理

#### 使用 Ray

```python
from vllm import LLM

llm = LLM(
    model="meta-llama/Llama-2-70b-hf",
    tensor_parallel_size=8,
    pipeline_parallel_size=2,
    distributed_executor_backend="ray",
)
```

#### 使用 torchrun

```bash
torchrun --nproc_per_node=2 -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-2-7b-hf \
  --tensor-parallel-size 2
```

### 6.5 CLI 工具

```bash
# 查看版本
vllm --version

# 收集环境信息
vllm collect-env

# 基准测试
vllm benchmark throughput --model meta-llama/Llama-2-7b-hf
vllm benchmark latency --model meta-llama/Llama-2-7b-hf
vllm benchmark serve --model meta-llama/Llama-2-7b-hf
```

### 6.6 运行测试

```bash
# 安装测试依赖
uv pip install -r requirements/test/cuda.in

# 运行特定测试
.venv/bin/python -m pytest tests/basic_correctness/test_basic_correctness.py -v

# 运行所有基础正确性测试
.venv/bin/python -m pytest tests/basic_correctness/ -v
```

### 6.7 代码检查

```bash
# 安装 lint 依赖
uv pip install -r requirements/lint.txt
pre-commit install

# 运行所有检查
pre-commit run --all-files

# 运行特定检查
pre-commit run ruff-check --all-files
pre-commit run mypy-3.12 --all-files --hook-stage manual
```

---

## 7. 配置系统

### 7.1 配置类层次

```
VllmConfig
├── ModelConfig           # 模型配置（架构、dtype、分词器等）
├── CacheConfig           # KV 缓存配置
├── ParallelConfig        # 并行配置（TP/PP/DP/EP）
├── SchedulerConfig       # 调度器配置
├── DeviceConfig          # 设备配置
├── LoRAConfig            # LoRA 配置
├── QuantizationConfig    # 量化配置
├── CompilationConfig     # 编译配置（torch.compile / CUDA Graph）
├── ObservabilityConfig   # 可观测性配置
├── AttentionConfig       # 注意力后端配置
├── SpeculativeConfig     # 推测解码配置
├── StructuredOutputsConfig # 结构化输出配置
├── LoadConfig            # 模型加载配置
├── OffloadConfig         # 卸载配置
├── ProfilerConfig        # 性能分析配置
├── MultimodalConfig      # 多模态配置
├── KVTransferConfig      # KV 传输配置
├── ECTransferConfig      # EC 传输配置
├── KVEventsConfig        # KV 事件配置
├── WeightTransferConfig  # 权重传输配置
├── ReasoningConfig       # 推理内容配置
├── MambaConfig           # Mamba 配置
├── DiffusionConfig       # 扩散模型配置
├── PoolerConfig          # 池化配置
├── KernelConfig          # 内核配置
└── SpeechToTextConfig    # 语音转文字配置
```

### 7.2 环境变量配置

vLLM 支持大量环境变量来控制运行时行为。

**常用环境变量：**
- `VLLM_TENSOR_PARALLEL_SIZE`：张量并行大小
- `VLLM_PIPELINE_PARALLEL_SIZE`：流水线并行大小
- `VLLM_MAX_NUM_BATCHED_TOKENS`：最大批处理 token 数
- `VLLM_USE_V1`：是否使用 v1 引擎
- `VLLM_LOGGING_LEVEL`：日志级别
- `VLLM_CUDA_GRAPH_ENABLE`：是否启用 CUDA 图

完整列表参见 [vllm/envs.py](file:///workspace/vllm/envs.py)。

---

## 8. 扩展与插件机制

### 8.1 插件系统

**位置**：[vllm/plugins/](file:///workspace/vllm/plugins/)

vLLM 提供了插件机制，支持以下类型的插件：

- **IO 处理器插件**：自定义输入输出处理
- **LoRA 解析器插件**：自定义 LoRA 权重加载
- **平台插件**：自定义硬件平台支持
- **调度器插件**：自定义调度策略
- **统计日志插件**：自定义指标日志

### 8.2 模型扩展

添加新模型架构：

1. 在 `vllm/model_executor/models/` 中创建模型实现
2. 在 `vllm/model_executor/models/registry.py` 中注册
3. 在 `vllm/transformers_utils/configs/` 中添加配置解析（如需要）
4. 在 `vllm/transformers_utils/processors/` 中添加处理器（如需要）

### 8.3 自定义注意力后端

在 `vllm/v1/attention/backends/` 中注册新的注意力后端，实现统一的接口。

---

## 附录

### A. 参考资源

- **官方文档**：https://docs.vllm.ai
- **GitHub**：https://github.com/vllm-project/vllm
- **论文**：[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- **博客**：https://blog.vllm.ai/

### B. 贡献指南

参见 [CONTRIBUTING.md](file:///workspace/CONTRIBUTING.md) 和 [AGENTS.md](file:///workspace/AGENTS.md)。

### C. 许可证

Apache License 2.0 - 参见 [LICENSE](file:///workspace/LICENSE)。
