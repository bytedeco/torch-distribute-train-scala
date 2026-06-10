# Distribute-Train-Scala

[![License](https://img.shields.io/badge/license-MIT-blue?style=for-the-badge)](LICENSE)
[![Scala](https://img.shields.io/badge/scala-3.8.3-DC322F?style=for-the-badge)](https://www.scala-lang.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-EE4C2C?style=for-the-badge)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-13.1-76B900?style=for-the-badge)](https://developer.nvidia.com/cuda-toolkit)
[![JavaCPP](https://img.shields.io/badge/JavaCPP-1.5.13-FF6600?style=for-the-badge)](https://github.com/bytedeco/javacpp)

[English](README.md) | [简体中文](README_zh.md)

## 目录

- [项目介绍](#项目介绍)
- [核心特色](#核心特色)
- [核心组件](#核心组件)
- [安装指南](#安装指南)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [支持的训练器](#支持的训练器)
- [量化方法](#量化方法)
- [基准测试与演示](#基准测试与演示)
- [高级用法](#高级用法)
- [贡献指南](#贡献指南)
- [许可证](#许可证)

## 项目介绍

**distribute-train-scala** 是一个基于 Scala 3 的全功能分布式深度学习框架，为 JVM 提供生产级别的 GPU 加速训练能力。通过 Bytedeco 的 JavaCPP 绑定，它实现了与原生 PyTorch、CUDA 及整个 GPU 计算生态的**零复制互操作**，让研究者和工程师可以直接在 Scala/JVM 环境中原型设计和部署分布式训练工作负载，而不牺牲性能或原生能力。

适用人群：深度学习研究者、ML 工程师、系统工程师，以及希望在 JVM 生态中体验原生分布式训练的开发者。

## 核心特色

### 🚀 高性能原生集成
- **直接 libtorch 访问**：通过 JavaCPP 完整暴露 PyTorch C++ API，零开销绑定
- **CUDA 13.1 + GPU 支持**：多卡训练，原生 NCCL/Gloo 后端，自动设备管理
- **原生库生态集成**：开箱即用的 OpenBLAS、OpenCV、FFmpeg 支持
- **零复制数据传输**：JVM 与原生层之间的直接张量共享

### 📡 生产级分布式训练
- **DDP（分布式数据并行）**：多 GPU 数据并行，通过 NCCL 同步梯度规约
- **FSDP（完全分片数据并行）**：跨分布式 rank 的模型参数分片，大模型内存高效训练
- **ProcessGroup 抽象**：可插拔的 NCCL/Gloo 通信后端，统一的 API 接口
- **分布式采样器**：`DistributedSampler` 支持 epoch 洗牌和 rank 均衡分区
- **容错机制**：检查点/恢复机制，适应长时间分布式任务

### 🎯 混合精度与性能优化
- **AutoCast（AMP）**：自动精度转换（FP16、BF16、FP32），减少显存占用，加速计算
- **GradScaler**：混合精度训练的损失缩放稳定性保证
- **张量融合**：高效梯度聚合，减少通信开销

### 🔢 高级量化框架
- **FP8 量化**：E4M3FN（推理）和 E5M2（训练）格式，极限内存效率
- **动态与静态量化**：运行时自适应和基于校准的量化策略
- **QuantizedLinear 层**：标准线性层的即插即用替代品，通道级量化
- **校准工具**：直方图法量化参数估计

### 📊 综合基准测试套件
- **DDP/FSDP 效率基准**：吞吐量、扩展效率、通信开销分析
- **后端性能测试**：NCCL vs Gloo 多拓扑对比基准
- **量化影响分析**：FP8 的端到端性能测量
- **并发与稳定性测试**：多 rank 并发训练、容错能力评估
- **可定制指标**：AUC、损失曲线、每样本吞吐量、通信时间分解

### 🎪 丰富的演示与示例套件
- **Transformer 模型**：完整的 PyTorch Transformer 实现，支持注意力机制
- **FlashAttention 集成**：高性能注意力核心的演示
- **视觉工作负载**：使用 OpenCV 和 FFmpeg 的图像处理管道
- **CuPy-to-Java 互操作**：通过原生库实现 NumPy 风格的数组操作
- **JIT/AOT 编译**：TorchScript 导出和推理模式
- **CUDA 核心访问**：低级 CUDA API 使用示例

### 🏗️ 生产就绪的架构设计
- **模块化训练器设计**：可扩展的训练器基类支持自定义训练循环
- **类型安全的 Scala 3 API**：充分利用 Scala 的类型系统进行编译时安全
- **统一配置管理**：DDPConfig / FSDPConfig 确保训练可复现性
- **资源管理**：通过 `AutoCloseable` 模式自动清理
- **详细日志记录**：Rank 感知的详细日志便于分布式调试

## 核心组件

| 组件 | 功能 | 主要类 |
|------|------|--------|
| **训练器** | 编排分布式训练循环 | `DDPTrainer`、`FSDPTrainer`、基础训练工具 |
| **分布式** | 通信与协调 | `ProcessGroupWrapper`、`DistributedStore`、`DistributedConfig` |
| **采样** | 跨 rank 数据分布 | `DistributedSampler` 及洗牌与批量处理 |
| **AMP** | 混合精度训练 | `AutoCast`（FP16/BF16）、`GradScaler` 损失缩放 |
| **量化** | 低精度推理与训练 | `FP8Quantizer`、`QuantizedLinear`、校准工具 |
| **基准** | 性能分析与回归测试 | 13+ 独立基准程序 |
| **演示** | 参考实现 | Transformer、FlashAttention、视觉、CuPy 互操作例子 |

## 安装指南

### 系统要求

- **操作系统**：Linux x86_64（Bytedeco 原生库目标平台）
- **Java**：JDK 17+（推荐 OpenJDK 或 Azul）
- **构建工具**：sbt 1.9+（Scala 构建工具）
- **GPU（可选）**：NVIDIA GPU + 与 CUDA 13.1 兼容的驱动
  - 驱动支持计算能力 3.5+（Tesla K40 或更新）
  - 对于 RTX/A100 系列：推荐最新驱动

### 源码安装

```bash
# 克隆仓库
git clone https://github.com/your-org/distribute-train-scala.git
cd distribute-train-scala

# 编译和测试
sbt compile
sbt test  # 可选

# 打包为 JAR（CPU 兼容）
sbt package

# 或：创建 fat JAR（需要 sbt-assembly 插件）
sbt assembly
```

### 构建配置（build.sbt）

```scala
ThisBuild / scalaVersion := "3.8.3"

libraryDependencies ++= Seq(
  // PyTorch + JavaCPP 核心
  "org.bytedeco" % "pytorch" % "2.10.0-1.5.13",
  
  // CUDA 运行时（v13.1）
  "org.bytedeco" % "cuda" % "13.1-9.19-1.5.13",
  
  // 可选：GPU 特定库
  "org.bytedeco" % "cuda-redist-cublas" % "13.1-9.19-1.5.13",
  "org.bytedeco" % "cuda-redist-cudnn" % "13.1-9.19-1.5.13",
  
  // 线性代数与视觉
  "org.bytedeco" % "openblas" % "0.3.31-1.5.13",
  "org.bytedeco" % "opencv" % "4.13.0-1.5.13",
  
  // 序列化
  "com.google.code.gson" % "gson" % "2.14.0"
)
```

## 快速开始

### 示例 1：使用 DDP 的单 GPU 训练设置

```scala
import torch.distributed._
import org.bytedeco.pytorch._
import org.bytedeco.pytorch.global.torch as pt

// 初始化分布式训练（rank=0，world_size=2）
val config = DistributedConfig(
  rank = 0,
  worldSize = 2,
  masterAddr = "localhost",
  masterPort = 29500,
  backend = BackendType.NCCL  // 或 GLOO
)

val store = DistributedStore.fileStore(
  filePath = "/tmp/torch-store",
  rank = config.rank,
  worldSize = config.worldSize
)

val processGroup = ProcessGroupWrapper.create(store, config)

// 创建模型和训练器
val model: Module = new SimpleNet(inputSize = 784, hiddenSize = 128, numClasses = 10)
val trainer = new DDPTrainer(
  module = model,
  processGroup = processGroup,
  rank = config.rank,
  worldSize = config.worldSize
)

println(s"[Rank ${config.rank}] DDP 训练器初始化完成")
```

### 示例 2：使用 AMP 的混合精度训练

```scala
import torch.amp._
import org.bytedeco.pytorch.global.torch as pt

model.train(true)

for (epoch <- 0 until numEpochs) {
  for ((input, target) <- dataLoader) {
    // 启用自动混合精度（FP16）
    val autocast = AutoCast.cuda(AutoCast.Precision.FP16)
    
    try {
      val output = model.forward(input)
      val loss = pt.cross_entropy(output, target)
      
      // 损失缩放防止下溢
      val scaledLoss = loss.mul(new Scalar(gradScale))
      
      optimizer.zero_grad()
      scaledLoss.backward()
      optimizer.step()
      
    } finally {
      autocast.close()
    }
    
    println(f"损失: ${loss.item.floatValue}%8.4f")
  }
}
```

### 示例 3：FP8 量化推理

```scala
import torch.quantization._
import org.bytedeco.pytorch._

// 将模型权重量化为 FP8（E4M3FN 格式）
val quantizer = new FP8Quantizer(FP8Quantizer.FP8Type.E4M3FN)

model.eval()
for (param <- model.parameters) {
  val quantized = quantizer.quantize(param)
  param.copy_(quantized)
}

// 使用 FP8 进行推理（~4 倍显存减少）
val output = model.forward(input)
```

### 示例 4：运行分布式基准测试

```bash
# DDP 扩展性基准（2 个 GPU）
sbt "runMain torch.benchmark.DDPEfficiencyBenchmark --rank 0 --world-size 2 --master-addr localhost"

# FSDP 集成测试
sbt "runMain torch.benchmark.FSDPIntegrationBenchmark --shard-dim 4"

# 量化影响分析
sbt "runMain torch.benchmark.QuantizationBenchmark"

# 完整基准套件（多个模型）
sbt "runMain torch.benchmark.MainBenchmark"
```

## 项目结构

```
distribute-train-scala/
├── README.md                                 # 英文文档
├── README_zh.md                              # 中文文档
├── LICENSE                                   # MIT 许可证
├── build.sbt                                 # sbt 项目定义
│
├── src/main/scala/torch/
│   ├── SimpleNet.scala                       # 基础前馈网络
│   ├── BenchmarkNet.scala                    # 基准测试模型
│   ├── DistributedSampler.scala              # Rank 感知数据采样
│   │
│   ├── distributed/                          # 核心分布式训练
│   │   ├── ProcessGroupWrapper.scala         # NCCL/Gloo 抽象
│   │   ├── DDPTrainer.scala                  # 数据并行训练器
│   │   ├── FSDPTrainer.scala                 # 完全分片并行训练器
│   │   ├── DistributedConfig.scala           # 训练配置
│   │   ├── DistributedStore.scala            # Rank 协调存储
│   │   ├── ModuleForward.scala               # 模型前向包装
│   │   ├── BackendType.scala                 # NCCL / Gloo 选择器
│   │   ├── ShardingStrategy.scala            # FSDP 分片模式
│   │   └── StoreType.scala                   # 文件/TCP 存储选择
│   │
│   ├── amp/                                  # 自动混合精度
│   │   ├── AutoCast.scala                    # 精度上下文管理器
│   │   └── GradScaler.scala                  # 损失缩放工具
│   │
│   ├── quantization/                         # 量化框架
│   │   ├── Quantizer.scala                   # 基础量化器 trait
│   │   ├── FP8Quantizer.scala                # FP8（E4M3FN / E5M2）
│   │   └── QuantizedLinear.scala             # 量化线性层
│   │
│   ├── benchmark/                            # 综合基准测试
│   │   ├── MainBenchmark.scala               # 基准套件运行器
│   │   ├── DDPEfficiencyBenchmark.scala      # DDP 吞吐量与扩展性
│   │   ├── FSDPIntegrationBenchmark.scala    # FSDP 参数分片
│   │   ├── ProcessGroupNCCLBenchmark.scala   # NCCL 后端性能
│   │   ├── ProcessGroupGlooBenchmark.scala   # Gloo 后端性能
│   │   ├── QuantizationBenchmark.scala       # FP8 影响分析
│   │   ├── ConcurrencyBenchmark.scala        # 多 rank 稳定性
│   │   ├── RecoveryBenchmark.scala           # 容错测试
│   │   ├── FP8Benchmark.scala                # 详细 FP8 性能分析
│   │   ├── ComprehensiveStabilityBenchmark.scala  # 长时间运行测试
│   │   └── BenchmarkNet.scala                # 基准测试模型
│   │
│   ├── demo/                                 # 参考实现
│   │   ├── TransformerCUDAExampleV2.scala    # 完整 Transformer + CUDA
│   │   ├── FlashAttentionJavaExampleV2.scala # FlashAttention 核心演示
│   │   ├── PureCuApiTestV2.scala             # 低级 CUDA API
│   │   ├── CupyToJavaCorrectV4.scala         # NumPy 风格操作
│   │   ├── RealFSDPV3.scala                  # FSDP 完整示例
│   │   └── PagedAttentionVLLMV2.scala        # 分页注意力（vLLM 风格）
│   │
│   └── jit/ 及其他                           # 为未来扩展预留
│
├── src/main/resources/torch/                 # Java 参考实现
│   ├── DDPTraining.java                      # Java DDP 参考
│   ├── FSDPTraining.java                     # Java FSDP 参考
│   ├── BenchmarkNet.java                     # Java 基准模型
│   ├── distributed/                          # Java 分布式工具
│   ├── quantization/                         # Java 量化示例
│   └── demo/                                 # 其他 Java 演示
│
├── src/test/scala/                           # 单元测试与集成测试
│
└── project/
    └── build.properties                      # sbt 版本
```

## 支持的训练器

| 训练器 | 训练方法 | 通信协议 | 使用场景 |
|--------|---------|---------|----------|
| **DDPTrainer** | 数据并行 | NCCL / Gloo | 多 GPU 单节点或多节点，每个 rank 复制完整模型 |
| **FSDPTrainer** | 完全分片 | NCCL / Gloo | 大模型超过 GPU 显存；参数分片 + 梯度累积 |

两个训练器均支持：
- 自动同步模式（reduce-scatter、all-gather）
- 分片策略（FULL_SHARD、SHARD_GRAD_OP、NO_SHARD）
- 混合精度训练集成
- 检查点/恢复工作流

## 量化方法

| 方法 | 格式 | 精度 | 使用场景 | 文件大小缩减 |
|------|------|------|---------|------------|
| **FP8 动态** | E4M3FN / E5M2 | 8 位 | 实时推理、显存受限 | ~4 倍减少 |
| **FP8 静态** | E4M3FN | 8 位 | 训练后量化 | ~4 倍减少 |
| **INT8** | 有符号 8 位 | 8 位 | 嵌入式/边缘部署 | ~4 倍减少 |

## 基准测试与演示

### 运行基准测试

```bash
# 1. 编译
sbt compile

# 2. DDP 扩展性基准（改变 GPU 数量）
sbt "runMain torch.benchmark.DDPEfficiencyBenchmark"

# 3. FSDP 分片策略
sbt "runMain torch.benchmark.FSDPIntegrationBenchmark"

# 4. 通信后端（NCCL vs Gloo）
sbt "runMain torch.benchmark.ProcessGroupNCCLBenchmark"
sbt "runMain torch.benchmark.ProcessGroupGlooBenchmark"

# 5. 量化开销
sbt "runMain torch.benchmark.QuantizationBenchmark"

# 6. 完整套件
sbt "runMain torch.benchmark.MainBenchmark"
```

### 基准输出示例

```
============================================================
         Distribute-Train-Scala 基准测试套件
============================================================

--- DDP 扩展性测试（2 个 GPU）---
  Epoch 1: 吞吐量 = 1024 样本/秒，损失 = 0.5432
  Epoch 2: 吞吐量 = 1035 样本/秒，损失 = 0.4821
  扩展效率：98.2%

--- FSDP 分片（FULL_SHARD）---
  每 GPU 显存：2.3GB（DDP 模式下 4.1GB）
  计算开销：1.2%
  训练时间：125.4s / epoch

--- 量化（FP8）---
  模型大小：240MB (DDP) -> 60MB (FP8)
  推理延迟：12ms (FP32) -> 8ms (FP8)
  精度损失：0.2%

============================================================
```

## 高级用法

### 自定义通信后端选择

```scala
val config = DistributedConfig(
  rank = 0,
  worldSize = 4,
  backend = BackendType.NCCL  // GPU 集体操作高性能
  // 或：BackendType.GLOO      // CPU 友好，适配混合设置
)
```

### FSDP 分片策略

```scala
val trainer = new FSDPTrainer(
  module = model,
  processGroup = pg,
  shardingStrategy = ShardingStrategy.FULL_SHARD,    // 分片参数 + 梯度
  reshardAfterForward = true,                        // 前向前重新聚合
  useFullPrecision = false                           // 启用混合精度
)
```

### 检查点与恢复

```scala
// 保存检查点
val checkpoint = Map(
  "model" -> model.state_dict(),
  "optimizer" -> optimizer.state_dict(),
  "epoch" -> epoch
)
// 保存到磁盘...

// 恢复训练
val loaded = // 从磁盘加载
model.load_state_dict(loaded("model"))
optimizer.load_state_dict(loaded("optimizer"))
var epoch = loaded("epoch").asInstanceOf[Int]
```

## 贡献指南

我们欢迎贡献！请遵循以下指南：

1. Fork 本仓库
2. 创建特性分支（`git checkout -b feature/amazing-feature`）
3. 为新功能添加测试或基准
4. 确保所有基准测试通过
5. 提交清晰的提交信息（`git commit -m 'Add feature'`）
6. 推送到分支（`git push origin feature/amazing-feature`）
7. 创建描述清晰的 Pull Request

### 欢迎的贡献方向
- 额外的训练器实现（梯度累积、混合精度调度器）
- 新的量化方法（INT8、NF4 等）
- 额外的视觉模型和数据集
- 文档与教程
- 性能优化

## 许可证

MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

**最后更新**：2026-06-10

如有问题、基准需求或功能请求，敬请开启 GitHub issue 或发起讨论。 

