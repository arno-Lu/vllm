# vLLM Code Wiki

## 目录

1. [项目概述](#1-项目概述)
2. [整体架构](#2-整体架构)
3. [核心模块详解](#3-核心模块详解)
4. [关键类与函数](#4-关键类与函数)
5. [依赖关系](#5-依赖关系)
6. [构建系统](#6-构建系统)
7. [运行方式](#7-运行方式)
8. [配置系统](#8-配置系统)
9. [扩展与插件机制](#9-扩展与插件机制)

---

## 1. 项目概述

### 1.1 项目简介

**vLLM** 是一个高性能、高吞吐量的大语言模型（LLM）推理和服务引擎。它最初由加州大学伯克利分校的 Sky Computing Lab 开发，现已发展成为一个活跃的开源项目，拥有来自 2000 多名贡献者的社区支持。

**核心特性：**
- 最先进的服务吞吐量
- 基于 **PagedAttention** 的高效注意力键值内存管理
- 连续批处理、分块预填充、前缀缓存
- 支持多种量化方案（FP8、INT8、INT4、GPTQ、AWQ 等）
- 优化的注意力内核（FlashAttention、FlashInfer、Triton 等）
- 推测解码（n-gram、EAGLE、DFlash 等）
- 支持 200+ 种 Hugging Face 模型架构

### 1.2 项目结构总览

```
/workspace/
├── vllm/                  # 主要 Python 源代码
│   ├── v1/               # v1 引擎核心（新一代架构）
│   ├── config/           # 配置模块
│   ├── engine/           # 引擎入口
│   ├── entrypoints/      # 各种入口点（API、CLI等）
│   ├── model_executor/   # 模型执行器
│   ├── lora/             # LoRA 支持
│   ├── multimodal/       # 多模态支持
│   ├── distributed/      # 分布式通信
│   ├── kernels/          # 内核封装
│   └── utils/            # 工具函数
├── csrc/                 # C++/CUDA 源代码
├── tests/                # 测试套件
├── benchmarks/           # 性能基准测试
├── docs/                 # 文档
├── requirements/         # 依赖配置
├── docker/               # Docker 配置
├── rust/                 # Rust 代码（前端、解析器等）
├── examples/             # 示例模板
├── tools/                # 构建和工具脚本
└── scripts/              # 辅助脚本
```

---

## 2. 整体架构

### 2.1 架构分层

vLLM 采用分层架构设计，从下到上依次为：

```
┌─────────────────────────────────────────────────┐
│              入口层 (Entrypoints)               │
│  OpenAI API / gRPC / CLI / 离线推理             │
├─────────────────────────────────────────────────┤
│              引擎层 (Engine)                    │
│  LLMEngine / AsyncLLMEngine / EngineCore       │
├─────────────────────────────────────────────────┤
│              调度层 (Scheduler)                 │
│  请求调度 / KV Cache管理 / 批处理               │
├─────────────────────────────────────────────────┤
│              执行层 (Executor/Worker)           │
│  GPU Worker / CPU Worker / 分布式执行器         │
├─────────────────────────────────────────────────┤
│              模型层 (Model Executor)            │
│  模型定义 / 层实现 / 量化 / 内核                │
├─────────────────────────────────────────────────┤
│              硬件抽象层 (Platforms)             │
│  CUDA / ROCm / CPU / TPU / XPU                 │
└─────────────────────────────────────────────────┘
```

### 2.2 v1 新一代引擎架构

vLLM v1 是新一代引擎架构，核心组件包括：

- **EngineCore**: 引擎内部循环，负责调度和执行
- **Executor**: 执行器抽象，支持单进程、多进程、Ray 等
- **Worker**: 工作进程，负责实际的模型推理
- **KVCacheManager**: KV 缓存管理器，实现 PagedAttention
- **Scheduler**: 调度器，管理请求队列和批处理
- **Sampler**: 采样器，处理 token 采样逻辑

### 2.3 数据流

```
用户请求 → 入口点(API/CLI) → LLMEngine → InputProcessor 
         → EngineCore → Scheduler → KVCacheManager
         → Executor → Worker → ModelRunner
         → Sampler → OutputProcessor → 返回结果
```

---

## 3. 核心模块详解

### 3.1 引擎模块 (vllm/engine)

**位置**: [vllm/engine/](file:///workspace/vllm/engine)

**核心文件**:
- [llm_engine.py](file:///workspace/vllm/engine/llm_engine.py) - LLMEngine 入口（别名指向 v1）
- [async_llm_engine.py](file:///workspace/vllm/engine/async_llm_engine.py) - 异步引擎
- [arg_utils.py](file:///workspace/vllm/engine/arg_utils.py) - 引擎参数工具

**主要职责**:
- 提供对外的推理引擎接口
- 管理请求的生命周期
- 协调各个子模块的工作

### 3.2 v1 核心引擎 (vllm/v1)

**位置**: [vllm/v1/](file:///workspace/vllm/v1)

#### 3.2.1 Engine 子模块

**位置**: [vllm/v1/engine/](file:///workspace/vllm/v1/engine)

**核心类**:
- **LLMEngine**: 主引擎类，封装了完整的推理功能
  - 管理 VllmConfig 配置
  - 初始化 InputProcessor 和 OutputProcessor
  - 管理 EngineCoreClient 与核心引擎通信
  - 支持添加请求、步进执行、获取输出等操作

- **EngineCore**: 引擎核心内部循环
  - 维护请求状态和调度逻辑
  - 协调 KV Cache 和调度器
  - 管理执行器和模型运行
  - 位置: [core.py](file:///workspace/vllm/v1/engine/core.py)

- **AsyncLLMEngine**: 异步版本的引擎
  - 基于 asyncio 的异步接口
  - 适合高并发服务场景

- **InputProcessor**: 输入处理器
  - 将 EngineInput 转换为 EngineCoreRequest
  - 处理提示词、多模态输入等

- **OutputProcessor**: 输出处理器
  - 将引擎输出转换为用户友好的格式
  - 处理 detokenization、logprobs 等

#### 3.2.2 Core 子模块

**位置**: [vllm/v1/core/](file:///workspace/vllm/v1/core)

**核心组件**:

**KVCacheManager**: KV 缓存管理器
- 实现 PagedAttention 内存管理
- 管理 KV cache 块的分配和释放
- 支持前缀缓存和共享块
- 位置: [kv_cache_manager.py](file:///workspace/vllm/v1/core/kv_cache_manager.py)

**BlockPool**: 块池
- 管理空闲的 KV cache 块
- 提供块的分配和回收机制

**Scheduler**: 调度器
- 管理请求队列
- 决定每个 step 处理哪些请求
- 支持连续批处理和分块预填充
- 位置: [sched/scheduler.py](file:///workspace/vllm/v1/core/sched/scheduler.py)

**KVCacheCoordinator**: KV 缓存协调器
- 协调多个 KV cache 组
- 处理分布式场景下的 KV cache 同步

#### 3.2.3 Executor 子模块

**位置**: [vllm/v1/executor/](file:///workspace/vllm/v1/executor)

**执行器类型**:

- **UniprocExecutor**: 单进程执行器
  - 适用于单 GPU 场景
  - 最简单的执行模式

- **MultiprocExecutor**: 多进程执行器
  - 支持多 GPU 张量并行
  - 使用进程间通信
  - 位置: [multiproc_executor.py](file:///workspace/vllm/v1/executor/multiproc_executor.py)

- **RayExecutor**: Ray 分布式执行器
  - 支持大规模分布式推理
  - 基于 Ray 框架
  - 支持弹性伸缩

- **RayExecutorV2**: Ray 执行器 v2 版本
  - 改进的分布式架构

#### 3.2.4 Worker 子模块

**位置**: [vllm/v1/worker/](file:///workspace/vllm/v1/worker)

**Worker 类型**:

- **GPUWorker**: GPU 工作进程
  - 负责 GPU 上的模型执行
  - 管理 CUDA 图、内核等
  - 位置: [gpu_worker.py](file:///workspace/vllm/v1/worker/gpu_worker.py)

- **CPUWorker**: CPU 工作进程
  - 支持 CPU 推理
  - 优化的 CPU 内核

- **XPUWorker**: XPU 工作进程
  - 支持 Intel XPU 设备

- **GPUModelRunner**: GPU 模型运行器
  - 实际执行模型前向传播
  - 管理 CUDA 图捕获和重放

#### 3.2.5 Sample 子模块

**位置**: [vllm/v1/sample/](file:///workspace/vllm/v1/sample)

**核心类**:

- **Sampler**: 采样器
  - 从模型输出的 logits 中采样下一个 token
  - 支持多种采样策略：greedy、top-k、top-p、温度等
  - 应用惩罚项：重复惩罚、频率惩罚、存在惩罚
  - 位置: [sampler.py](file:///workspace/vllm/v1/sample/sampler.py)

- **RejectionSampler**: 拒绝采样器
  - 用于推测解码
  - 验证 draft token 的正确性

#### 3.2.6 Spec Decode 子模块

**位置**: [vllm/v1/spec_decode/](file:///workspace/vllm/v1/spec_decode)

**推测解码方案**:
- **NgramProposer**: N-gram 提议器
- **Medusa**: Medusa 架构
- **EAGLE**: EAGLE 推测解码
- **DraftModel**: Draft 模型方案
- **DFlash**: DFlash 方案

### 3.3 配置模块 (vllm/config)

**位置**: [vllm/config/](file:///workspace/vllm/config)

**核心配置类**:

- **VllmConfig**: 总配置类
  - 聚合所有子配置
  - 提供配置验证和管理
  - 位置: [vllm.py](file:///workspace/vllm/config/vllm.py)

- **ModelConfig**: 模型配置
  - 模型名称、架构、dtype 等
  - 量化配置

- **CacheConfig**: 缓存配置
  - KV cache 相关参数
  - 前缀缓存设置

- **ParallelConfig**: 并行配置
  - 张量并行、流水线并行、数据并行
  - 分布式执行器后端选择

- **SchedulerConfig**: 调度器配置
  - 调度策略参数
  - 批处理大小配置

- **QuantizationConfig**: 量化配置
  - 量化方案选择
  - 量化参数设置

- **CompilationConfig**: 编译配置
  - torch.compile 相关设置
  - CUDA 图模式

**优化级别**:
- `O0`: 无优化，快速启动
- `O1`: 快速优化，Dynamo+Inductor 编译和分段 CUDA 图
- `O2`: 完全优化，完整和分段 CUDA 图
- `O3`: 目前与 O2 相同

### 3.4 模型执行器 (vllm/model_executor)

**位置**: [vllm/model_executor/](file:///workspace/vllm/model_executor)

#### 3.4.1 Models 子模块

**位置**: [vllm/model_executor/models/](file:///workspace/vllm/model_executor/models)

支持 200+ 种模型架构，包括：

**Decoder-only 模型**:
- Llama 系列 (Llama, Llama2, Llama3, Llama4)
- Qwen 系列 (Qwen2, Qwen3, Qwen3-MoE)
- Gemma 系列 (Gemma, Gemma2, Gemma3, Gemma4)
- Mistral 系列
- DeepSeek 系列
- GPT-2, GPT-J, GPT-OSS
- 等等

**MoE 模型**:
- Mixtral
- DeepSeek-V2/V3
- Qwen2-MoE, Qwen3-MoE
- Granite-MoE
- 等等

**多模态模型**:
- LLaVA 系列
- Qwen-VL 系列
- Pixtral
- Llama4-MM
- Gemma3/4-MM
- 等等

**模型注册表**:
- 位置: [registry.py](file:///workspace/vllm/model_executor/models/registry.py)
- 管理模型架构到实现类的映射
- 支持动态注册和发现

#### 3.4.2 Layers 子模块

**位置**: [vllm/model_executor/layers/](file:///workspace/vllm/model_executor/layers)

**核心层**:
- **Attention layers**: 各种注意力实现
  - FlashAttention
  - FlashInfer
  - Triton attention
  - MLA (Multi-head Latent Attention)
  - MHC (Multi-head Convolution)

- **Linear layers**: 线性层实现
  - 支持多种量化格式
  - 融合优化

- **LayerNorm**: 层归一化
  - RMSNorm
  - Fused LayerNorm

- **VocabParallelEmbedding**: 词表并行嵌入
  - 支持张量并行

- **LogitsProcessor**: Logits 处理器
  - 处理输出 logits

#### 3.4.3 Model Loader 子模块

**位置**: [vllm/model_executor/model_loader/](file:///workspace/vllm/model_executor/model_loader)

**加载器类型**:
- **DefaultLoader**: 默认加载器
- **ShardedStateLoader**: 分片状态加载器
- **DummyLoader**: 虚拟加载器（测试用）
- **BitsAndBytesLoader**: BitsAndBytes 量化加载器
- **TensorizerLoader**: Tensorizer 快速加载器
- **ModelexpressLoader**: Modelexpress 加载器

### 3.5 入口点模块 (vllm/entrypoints)

**位置**: [vllm/entrypoints/](file:///workspace/vllm/entrypoints)

#### 3.5.1 OpenAI 兼容 API

**位置**: [vllm/entrypoints/openai/](file:///workspace/vllm/entrypoints/openai)

**核心组件**:
- **api_server.py**: FastAPI 服务器
  - 提供 OpenAI 兼容的 REST API
  - 支持聊天完成、补全、嵌入等
  - 位置: [api_server.py](file:///workspace/vllm/entrypoints/openai/api_server.py)

- **Serving 层**: 业务逻辑层
  - 请求验证和处理
  - 响应格式化

**支持的 API**:
- `/v1/chat/completions`: 聊天补全
- `/v1/completions`: 文本补全
- `/v1/embeddings`: 嵌入
- `/v1/models`: 模型列表
- `/v1/responses`: Responses API

#### 3.5.2 CLI 入口

**位置**: [vllm/entrypoints/cli/](file:///workspace/vllm/entrypoints/cli)

**子命令**:
- `vllm serve`: 启动 API 服务
- `vllm launch`: 启动引擎
- `vllm bench`: 性能基准测试
- `vllm run_batch`: 批量推理
- `vllm collect_env`: 收集环境信息
- `vllm openai`: OpenAI API 相关工具

**主入口**: [main.py](file:///workspace/vllm/entrypoints/cli/main.py)

#### 3.5.3 其他入口点

- **Anthropic API**: Anthropic Messages API 兼容
- **gRPC Server**: gRPC 接口
- **Pooling**: 嵌入/池化任务
- **Speech-to-Text**: 语音转文字
- **Scale Out**: 横向扩展支持

### 3.6 LoRA 模块 (vllm/lora)

**位置**: [vllm/lora/](file:///workspace/vllm/lora)

**核心功能**:
- 多 LoRA 适配器支持
- 动态加载和卸载 LoRA 权重
- 支持 dense 和 MoE 层的 LoRA
- 基于 Punica 的高效 kernel

**核心组件**:
- **LoRAModelManager**: LoRA 模型管理器
- **LoRAWeights**: LoRA 权重管理
- **LoRARequest**: LoRA 请求封装
- **Layers**: LoRA 层实现（线性、嵌入等）

### 3.7 多模态模块 (vllm/multimodal)

**位置**: [vllm/multimodal/](file:///workspace/vllm/multimodal)

**支持的模态**:
- **图像**: 图像理解和生成
- **视频**: 视频理解
- **音频**: 语音识别和音频理解

**核心组件**:
- **MultiModalRegistry**: 多模态注册表
  - 管理不同模型的多模态处理逻辑
  - 位置: [registry.py](file:///workspace/vllm/multimodal/registry.py)

- **Media 处理**:
  - [image.py](file:///workspace/vllm/multimodal/image.py) - 图像处理
  - [video.py](file:///workspace/vllm/multimodal/video.py) - 视频处理
  - [audio.py](file:///workspace/vllm/multimodal/audio.py) - 音频处理

- **Processing 子模块**:
  - 输入处理流水线
  - 上下文管理
  - 虚拟令牌管理

### 3.8 分布式模块 (vllm/distributed)

**位置**: [vllm/distributed/](file:///workspace/vllm/distributed)

**并行策略**:
- **张量并行 (TP)**: 按层内维度切分
- **流水线并行 (PP)**: 按层切分
- **数据并行 (DP)**: 按样本切分
- **专家并行 (EP)**: MoE 专家并行
- **上下文并行 (CP)**: 按上下文长度切分

**核心组件**:
- **parallel_state.py**: 并行状态管理
  - 管理各种并行组
  - 提供并行通信原语

- **communication_op.py**: 通信操作
  - 封装各种集合通信

- **kv_transfer**: KV 传输
  - 支持 KV cache 的分布式传输

- **ec_transfer**: 专家通信
  - MoE 专家间通信

### 3.9 平台抽象 (vllm/platforms)

**位置**: [vllm/platforms/](file:///workspace/vllm/platforms)

**支持的平台**:
- **CUDA**: NVIDIA GPU
- **ROCm**: AMD GPU
- **CPU**: x86/ARM/PowerPC CPU
- **TPU**: Google TPU
- **XPU**: Intel XPU
- **Zen CPU**: 优化的 CPU 平台

**核心接口**: [interface.py](file:///workspace/vllm/platforms/interface.py)

### 3.10 工具模块 (vllm/utils)

**位置**: [vllm/utils/](file:///workspace/vllm/utils)

**主要工具**:
- **torch_utils.py**: PyTorch 工具函数
- **mem_utils.py**: 内存管理工具
- **hashing.py**: 哈希函数（用于前缀缓存）
- **async_utils.py**: 异步工具
- **collection_utils.py**: 集合工具
- **import_utils.py**: 导入工具
- **numa_utils.py**: NUMA 工具
- **network_utils.py**: 网络工具
- **gc_utils.py**: 垃圾回收工具

---

## 4. 关键类与函数

### 4.1 LLMEngine 类

**位置**: [vllm/v1/engine/llm_engine.py](file:///workspace/vllm/v1/engine/llm_engine.py)

vLLM 的主引擎类，提供高层次的推理接口。

**主要属性**:
- `vllm_config: VllmConfig` - 引擎配置
- `model_config: ModelConfig` - 模型配置
- `input_processor: InputProcessor` - 输入处理器
- `output_processor: OutputProcessor` - 输出处理器

**主要方法**:
- `add_request()` - 添加推理请求
- `step()` - 执行一步推理
- `abort_request()` - 中止请求
- `generate()` - 同步生成
- `close()` - 关闭引擎

### 4.2 EngineCore 类

**位置**: [vllm/v1/engine/core.py](file:///workspace/vllm/v1/engine/core.py)

引擎的核心内部循环，负责调度和执行推理步骤。

**主要职责**:
- 维护请求状态机
- 协调调度器和 KV 缓存
- 管理执行器生命周期
- 处理结构化输出
- 收集性能指标

**核心循环**:
1. 从请求队列获取待处理请求
2. 调度器决定当前 step 的批处理
3. KV Cache 管理器分配内存
4. 执行器执行模型前向传播
5. 采样器生成下一个 token
6. 更新请求状态
7. 返回输出

### 4.3 KVCacheManager 类

**位置**: [vllm/v1/core/kv_cache_manager.py](file:///workspace/vllm/v1/core/kv_cache_manager.py)

实现 PagedAttention 的 KV 缓存管理。

**核心概念**:
- **Block**: KV cache 的基本分配单元
- **Block Table**: 逻辑块到物理块的映射
- **Prefix Caching**: 公共前缀缓存共享

**主要方法**:
- `allocate()` - 为请求分配 KV cache 块
- `free()` - 释放 KV cache 块
- `swap_in()` / `swap_out()` - 主机-设备交换
- `get_block_ids()` - 获取块 ID 列表

### 4.4 Scheduler 类

**位置**: [vllm/v1/core/sched/scheduler.py](file:///workspace/vllm/v1/core/sched/scheduler.py)

请求调度器，管理请求队列和批处理策略。

**调度策略**:
- 连续批处理 (Continuous Batching)
- 分块预填充 (Chunked Prefill)
- 前缀缓存优化
- 优先级调度

**主要组件**:
- `RequestQueue`: 请求队列
- `SchedulerOutput`: 调度输出

### 4.5 GPUWorker 类

**位置**: [vllm/v1/worker/gpu_worker.py](file:///workspace/vllm/v1/worker/gpu_worker.py)

GPU 工作进程，负责在 GPU 上执行模型推理。

**主要职责**:
- 加载和管理模型权重
- 执行模型前向传播
- 管理 CUDA 图
- 处理 KV cache 操作
- 执行采样

**核心方法**:
- `init_device()` - 初始化设备
- `load_model()` - 加载模型
- `execute_model()` - 执行模型
- `start_worker_execution_loop()` - 启动执行循环

### 4.6 Sampler 类

**位置**: [vllm/v1/sample/sampler.py](file:///workspace/vllm/v1/sample/sampler.py)

采样器，从 logits 中采样下一个 token。

**采样流程**:
1. 转换 logits 为 float32
2. 应用允许 token 白名单
3. 应用禁用词排除
4. 应用 logit 处理器
5. 应用惩罚项（重复、频率、存在）
6. 应用温度
7. 应用 top-k / top-p
8. 采样下一个 token
9. 收集 logprobs

**支持的采样方法**:
- Greedy 采样
- 随机采样
- Top-k 采样
- Top-p (nucleus) 采样
- Min-p 采样
- Beam search

### 4.7 VllmConfig 类

**位置**: [vllm/config/vllm.py](file:///workspace/vllm/config/vllm.py)

总配置类，聚合所有子配置。

**子配置**:
- `model_config`: 模型配置
- `cache_config`: 缓存配置
- `parallel_config`: 并行配置
- `scheduler_config`: 调度器配置
- `device_config`: 设备配置
- `quantization_config`: 量化配置
- `compilation_config`: 编译配置
- `lora_config`: LoRA 配置
- `observability_config`: 可观测性配置
- `speculative_config`: 推测解码配置
- 等等

### 4.8 ModelRegistry

**位置**: [vllm/model_executor/models/registry.py](file:///workspace/vllm/model_executor/models/registry.py)

模型架构注册表。

**主要功能**:
- 注册模型架构到实现类的映射
- 支持动态发现和加载
- 管理模型能力标签（多模态、池化等）
- 提供模型架构查询接口

---

## 5. 依赖关系

### 5.1 Python 依赖

**核心依赖**（来自 [requirements/common.txt](file:///workspace/requirements/common.txt)）:

| 依赖包 | 用途 |
|--------|------|
| `torch` | 深度学习框架（版本 2.11.0） |
| `transformers` | Hugging Face 模型和 tokenizer（>= 5.5.3） |
| `tokenizers` | 快速 tokenizer（>= 0.21.1） |
| `fastapi` | API 服务器框架 |
| `uvicorn` | ASGI 服务器 |
| `pydantic` | 数据验证（>= 2.12.0） |
| `numpy` | 数值计算 |
| `safetensors` | 安全张量格式（>= 0.6.2） |
| `sentencepiece` | SentencePiece tokenizer |
| `protobuf` | 协议缓冲区（gRPC 等） |
| `aiohttp` | 异步 HTTP |
| `prometheus_client` | Prometheus 指标 |
| `pillow` | 图像处理 |
| `opencv-python-headless` | 视频处理 |
| `xgrammar` | 结构化输出（xgrammar 后端） |
| `outlines_core` | 结构化输出（outlines 后端） |
| `llguidance` | 结构化输出（guidance 后端） |
| `lm-format-enforcer` | 结构化输出（lm-format-enforcer 后端） |
| `pyzmq` | ZeroMQ 通信 |
| `msgspec` | 快速序列化 |
| `opentelemetry-*` | OpenTelemetry 追踪 |
| `mcp` | 模型上下文协议 |
| `compressed-tensors` | 压缩张量 |
| `einops` | 张量操作 |
| `cloudpickle` | 序列化支持 |
| `blake3` | 快速哈希 |
| `py-cpuinfo` | CPU 信息检测 |

### 5.2 特定平台依赖

**CUDA**:
- [requirements/cuda.txt](file:///workspace/requirements/cuda.txt)
- CUDA Toolkit
- cuDNN
- NCCL

**ROCm**:
- [requirements/rocm.txt](file:///workspace/requirements/rocm.txt)
- ROCm 库
- RCCL

**CPU**:
- [requirements/cpu.txt](file:///workspace/requirements/cpu.txt)
- oneDNN / MKL
- 向量运算库

**TPU**:
- [requirements/tpu.txt](file:///workspace/requirements/tpu.txt)
- Pytorch XLA

**XPU**:
- [requirements/xpu.txt](file:///workspace/requirements/xpu.txt)
- Intel oneAPI

### 5.3 构建依赖

来自 [pyproject.toml](file:///workspace/pyproject.toml):

- `cmake >= 3.26.1` - C++ 构建系统
- `ninja` - 构建工具
- `setuptools` - Python 包构建
- `setuptools-scm` - 版本管理
- `setuptools-rust` - Rust 扩展构建
- `jinja2` - 模板引擎
- `torch == 2.11.0` - PyTorch

### 5.4 内部模块依赖

```
LLMEngine
├── InputProcessor
│   ├── Renderer
│   └── MultiModalRegistry
├── OutputProcessor
│   ├── Tokenizer
│   └── LogprobsProcessor
├── EngineCoreClient
└── EngineCore
    ├── Scheduler
    │   └── RequestQueue
    ├── KVCacheManager
    │   ├── BlockPool
    │   └── KVCacheCoordinator
    ├── Executor
    │   └── Worker
    │       ├── GPUModelRunner
    │       │   ├── Model (nn.Module)
    │       │   └── Sampler
    │       └── KVCacheOps
    └── StructuredOutputManager
```

---

## 6. 构建系统

### 6.1 构建系统概述

vLLM 使用混合构建系统：
- **Python**: setuptools + setuptools-scm
- **C++/CUDA**: CMake + Ninja
- **Rust**: setuptools-rust + Cargo

### 6.2 Python 包构建

**构建配置**: [pyproject.toml](file:///workspace/pyproject.toml)

**构建后端**: `setuptools.build_meta`

**版本管理**: 使用 `setuptools-scm` 从 Git 标签自动生成版本号。

### 6.3 C++/CUDA 扩展

**CMake 配置**: [CMakeLists.txt](file:///workspace/CMakeLists.txt)

**核心 C++ 源代码** ([csrc/](file:///workspace/csrc)):
- `attention/` - 注意力内核
- `core/` - 核心数据结构
- `cpu/` - CPU 内核实现
- `cutlass_extensions/` - CUTLASS 扩展
- `libtorch_stable/` - 稳定的 LibTorch 内核
- `moe/` - MoE 相关内核
- `quantization/` - 量化内核
- `quickreduce/` - 快速归约
- `rocm/` - ROCm 特定实现

**外部项目** ([cmake/external_projects/](file:///workspace/cmake/external_projects)):
- `vllm_flash_attn.cmake` - FlashAttention
- `flashmla.cmake` - FlashMLA
- `deepgemm.cmake` - DeepGEMM
- `triton_kernels.cmake` - Triton 内核
- `qutlass.cmake` - QK 量化 CUTLASS
- `fmha_sm100.cmake` - Blackwell FMHA

### 6.4 Rust 组件

**Rust 项目**: [rust/](file:///workspace/rust)

**构建工具**:
- [tools/build_rust.py](file:///workspace/tools/build_rust.py) - Rust 构建脚本
- [build_rust.sh](file:///workspace/build_rust.sh) - Rust 构建脚本

**Rust 组件**（通过 PyO3 绑定到 Python）:
- 前端解析器
- Tokenizer
- 工具调用解析器
- 推理解析器

### 6.5 构建命令

**从源码安装（推荐开发方式）**:

```bash
# Python 仅更改
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto

# C/C++ 更改也需要编译
uv pip install -e . --torch-backend=auto
```

**预编译安装**:
```bash
uv pip install vllm
```

---

## 7. 运行方式

### 7.1 环境准备

**安装 uv**:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**创建虚拟环境**:
```bash
uv venv --python 3.12
source .venv/bin/activate
```

**安装开发依赖**:
```bash
uv pip install -r requirements/lint.txt
pre-commit install
```

### 7.2 安装 vLLM

**使用预编译包（快速）**:
```bash
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
```

**从源码编译**:
```bash
uv pip install -e . --torch-backend=auto
```

### 7.3 启动 API 服务

**OpenAI 兼容 API**:
```bash
vllm serve <model_name>
```

**常用选项**:
```bash
vllm serve meta-llama/Llama-2-7b-chat-hf \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 4096 \
  --port 8000 \
  --host 0.0.0.0
```

### 7.4 离线推理

**使用 Python API**:
```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-2-7b-chat-hf")
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

outputs = llm.generate(["Hello, how are you?"], sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

**批量推理 CLI**:
```bash
vllm run_batch <model_name> --input-file prompts.txt
```

### 7.5 性能基准测试

**吞吐量基准**:
```bash
vllm bench throughput <model_name>
```

**延迟基准**:
```bash
vllm bench latency <model_name>
```

**服务基准**:
```bash
vllm bench serve <model_name>
```

### 7.6 分布式推理

**张量并行**:
```bash
vllm serve <model> --tensor-parallel-size 4
```

**流水线并行**:
```bash
vllm serve <model> --pipeline-parallel-size 2
```

**数据并行**:
```bash
vllm serve <model> --data-parallel-size 2
```

**多节点 (Ray)**:
```bash
# Head node
ray start --head

# Worker nodes
ray start --address=<head-ip>:6379

# 启动服务
vllm serve <model> --distributed-executor-backend ray
```

### 7.7 Docker 部署

**Docker 镜像**:
- [docker/Dockerfile](file:///workspace/docker/Dockerfile) - CUDA 版本
- [docker/Dockerfile.cpu](file:///workspace/docker/Dockerfile.cpu) - CPU 版本
- [docker/Dockerfile.rocm](file:///workspace/docker/Dockerfile.rocm) - ROCm 版本
- [docker/Dockerfile.tpu](file:///workspace/docker/Dockerfile.tpu) - TPU 版本
- [docker/Dockerfile.xpu](file:///workspace/docker/Dockerfile.xpu) - XPU 版本

**构建镜像**:
```bash
docker build -f docker/Dockerfile -t vllm:latest .
```

**运行容器**:
```bash
docker run --gpus all -p 8000:8000 \
  vllm:latest vllm serve <model_name>
```

---

## 8. 配置系统

### 8.1 配置层级

vLLM 的配置采用层级结构：

```
VllmConfig
├── ModelConfig
├── CacheConfig
├── ParallelConfig
├── SchedulerConfig
├── DeviceConfig
├── LoadConfig
├── LoRAConfig
├── QuantizationConfig (通过 ModelConfig)
├── CompilationConfig
├── ObservabilityConfig
├── SpeculativeConfig
├── StructuredOutputsConfig
├── KVTransferConfig
├── ECTransferConfig
├── KVEventsConfig
├── ProfilerConfig
├── OffloadConfig
├── ReasoningConfig
├── AttentionConfig
├── KernelConfig
├── MambaConfig
├── MultimodalConfig
├── DiffusionConfig
├── PoolerConfig
└── WeightTransferConfig
```

### 8.2 环境变量配置

vLLM 支持通过环境变量配置，主要定义在 [vllm/envs.py](file:///workspace/vllm/envs.py)。

**常用环境变量**:

| 环境变量 | 说明 |
|----------|------|
| `VLLM_TARGET_DEVICE` | 目标设备（cuda/rocm/cpu/tpu/xpu） |
| `VLLM_USE_PRECOMPILED` | 使用预编译扩展 |
| `VLLM_GPU_MEMORY_UTILIZATION` | GPU 内存利用率 |
| `VLLM_MAX_MODEL_LEN` | 最大模型长度 |
| `VLLM_TENSOR_PARALLEL_SIZE` | 张量并行大小 |
| `VLLM_LOG_LEVEL` | 日志级别 |
| `VLLM_CUDA_GRAPH_LEVEL` | CUDA 图级别 |
| `VLLM_ENABLE_PREFIX_CACHING` | 启用前缀缓存 |
| `VLLM_KV_CACHE_DTYPE` | KV cache 数据类型 |

### 8.3 CLI 参数

**主要参数类别**:
- 模型相关参数
- 并行相关参数
- 调度相关参数
- 缓存相关参数
- 量化相关参数
- 服务相关参数

参数定义在 [vllm/engine/arg_utils.py](file:///workspace/vllm/engine/arg_utils.py)。

### 8.4 配置工具函数

位置: [vllm/config/utils.py](file:///workspace/vllm/config/utils.py)

- `@config` 装饰器：定义配置类
- `replace()`: 创建修改后的配置副本
- `SupportsHash`: 配置哈希支持

---

## 9. 扩展与插件机制

### 9.1 插件系统

**入口点定义** ([pyproject.toml](file:///workspace/pyproject.toml)):
```toml
[project.entry-points."vllm.general_plugins"]
lora_filesystem_resolver = "..."
lora_hf_hub_resolver = "..."
```

**插件类型**:
- LoRA 解析器插件
- IO 处理器插件
- 调度器插件
- 平台插件
- 统计日志插件

### 9.2 模型扩展

**添加新模型**:
1. 在 `vllm/model_executor/models/` 中创建模型实现
2. 在 `registry.py` 中注册模型架构
3. 实现必要的接口

**模型接口**:
- [interfaces.py](file:///workspace/vllm/model_executor/models/interfaces.py) - 能力接口
- [interfaces_base.py](file:///workspace/vllm/model_executor/models/interfaces_base.py) - 基础接口

### 9.3 量化扩展

**量化配置**: [vllm/config/quantization.py](file:///workspace/vllm/config/quantization.py)

**支持的量化方案**:
- FP8 / MXFP8 / MXFP4 / NVFP4
- INT8 / INT4
- GPTQ / AWQ
- GGUF
- Compressed-tensors
- ModelOpt
- TorchAO
- BitsAndBytes

### 9.4 注意力后端

**注意力后端注册表** 位置: [vllm/v1/attention/](file:///workspace/vllm/v1/attention)

**支持的后端**:
- FlashAttention
- FlashInfer
- Triton
- TRTLLM-GEN
- FlashMLA
- FlexAttention

### 9.5 结构化输出后端

**位置**: [vllm/v1/structured_output/](file:///workspace/vllm/v1/structured_output)

**后端实现**:
- xgrammar
- outlines
- guidance (llguidance)
- lm-format-enforcer

### 9.6 工具调用解析器

**位置**: [vllm/tool_parsers/](file:///workspace/vllm/tool_parsers)

**支持的格式**:
- OpenAI 函数调用
- Anthropic 工具使用
- Mistral 工具调用
- Llama 工具调用
- Qwen 工具调用
- DeepSeek 工具调用
- Gemma 工具调用
- 等等

### 9.7 推理解析器

**位置**: [vllm/reasoning/](file:///workspace/vllm/reasoning)

**支持的推理格式**:
- DeepSeek-R1
- Qwen3 推理
- Gemma4 推理
- Mistral 推理
- 等等

---

## 附录

### A. 重要文件索引

| 文件 | 说明 |
|------|------|
| [README.md](file:///workspace/README.md) | 项目说明 |
| [pyproject.toml](file:///workspace/pyproject.toml) | Python 项目配置 |
| [setup.py](file:///workspace/setup.py) | 安装脚本 |
| [CMakeLists.txt](file:///workspace/CMakeLists.txt) | C++ CMake 配置 |
| [AGENTS.md](file:///workspace/AGENTS.md) | AI 贡献指南 |
| [CONTRIBUTING.md](file:///workspace/CONTRIBUTING.md) | 贡献指南 |
| [SECURITY.md](file:///workspace/SECURITY.md) | 安全政策 |

### B. 测试结构

测试代码位于 [tests/](file:///workspace/tests)，包括：

- `basic_correctness/` - 基本正确性测试
- `distributed/` - 分布式测试
- `models/` - 模型测试
- `kernels/` - 内核测试
- `lora/` - LoRA 测试
- `quantization/` - 量化测试
- `multimodal/` - 多模态测试
- `entrypoints/` - 入口点测试
- `v1/` - v1 引擎测试

**运行测试**:
```bash
.venv/bin/python -m pytest tests/path/to/test_file.py -v
```

### C. 代码规范

- **行长度**: 88 字符
- **代码风格**: Google-style docstrings
- **Linter**: ruff + mypy
- **格式化**: ruff format
- **Pre-commit**: 使用 pre-commit 钩子

**运行 lint**:
```bash
pre-commit run --all-files
```

---

*本文档基于 vLLM 项目代码库自动生成，最后更新时间: 2026-07-07*
