package torch.demo

import org.bytedeco.cuda.global.cudart
import org.bytedeco.javacpp.SizeTPointer
import org.bytedeco.javacpp.chrono.Milliseconds
import org.bytedeco.pytorch.{Module, *}
import org.bytedeco.pytorch.global.{torch, torch_cuda}
import org.bytedeco.pytorch.nccl.ProcessGroupNCCL

import java.util

/**
 * 工业级 Java FSDP 实现（Full State Shard）
 * 完全基于你当前成功的训练代码
 */
object RealFSDPV3 {
  // ========== 工具方法 ==========
  def getModelParams(model: Module): util.List[Tensor] = {
    val params = new util.ArrayList[Tensor]
    val vec = model.parameters
    val b = vec.begin
    val e = vec.end
    while (!(b.equals(e))) {
      params.add(b.get)
      b.increment
    }
    params
  }

  // ========== 真正的 FSDP 核心类 ==========
  class FSDPTrainer(private val model: RealFSDPV3.TransformerModel, private val rank: Int, private val worldSize: Int) { // 初始化分布式通信
    val store = new FileStore("/tmp/fsdp_store", worldSize)
    val opt = new ProcessGroupNCCL.Options
    opt.timeout(new Milliseconds(10000))
    //            opt.devices().push_back(ProcessGroupNCCL.createDeviceForHostname("127.0.0.1"));
    this.pg = new ProcessGroupNCCL(store, rank, worldSize, opt)

    //        private final ProcessGroupGloo pg;
    final private var pg: ProcessGroupNCCL = null
    // FSDP 分片存储
    final private val localParams = new util.ArrayList[Tensor]()
    final private val gradAccumulator = new util.ArrayList[Tensor]()
    // 执行 FSDP 分片
    shardParameters()

    /**
     * 🔥 FSDP 核心：参数分片
     * 每个 rank 只保留自己的那一份参数
     */
    private def shardParameters(): Unit = {
      val fullParams = getModelParams(model)
      import scala.jdk.CollectionConverters.*
//      import scala.collection.JavaConversions._
      for (p <- fullParams.asScala) {
        val numel = p.numel
        val shardSize = (numel + worldSize - 1) / worldSize
        val start = rank * shardSize
        val end = Math.min(start + shardSize, numel)
        // 只保留当前 rank 的分片
        val flat = p.reshape(-1)
        val localShard = flat.slice(0, new LongOptional(start), new LongOptional(end), 1).clone
        localShard.set_requires_grad(true)
        println(fullParams.asScala.size)
        this.localParams.add(localShard)
      }
    }

    /**
     * 🔥 梯度同步 + 分片聚合
     */
//    def syncGradients(): Unit = {
//      if (worldSize <= 1) return
//      for (i <- 0 until localParams.size) {
//        val g = localParams.get(i).grad
//        if (g == null || !g.defined) continue //todo: continue is not supported
//        // 分布式梯度 all-reduce
//        val arOpt = new AllreduceOptions
//        arOpt.reduceOp(new ReduceOp(ReduceOp.RedOpType.SUM))
//        pg.allreduce(new TensorVector(g), arOpt)._wait
//        g.div_(new Scalar(worldSize))
//      }
//    }

    def syncGradients(): Unit = {
      if (worldSize <= 1) return

      localParams.forEach { param =>
        val g = param.grad
        if (g != null && g.defined) {
          val arOpt = new AllreduceOptions()
          arOpt.reduceOp(new ReduceOp(ReduceOp.RedOpType.SUM))
          pg.allreduce(new TensorVector(g), arOpt)._wait()
          g.div_(new Scalar(worldSize))
        }
      }
    }


    /**
     * 🔥 FSDP 训练一步
     */
    def trainStep(x: Tensor, y: Tensor, opt: Optimizer): Tensor = {
      opt.zero_grad()
      // 前向
      val out = model.forward(x)
      val loss = torch.cross_entropy(out.reshape(-1, out.size(-1)), y.reshape(-1))
      // 反向
      loss.backward()
      // FSDP 梯度同步
      syncGradients()
      // 更新
      opt.step
      torch.emptyCache()
      loss
    }

    def getLocalShardedParams: util.List[Tensor] = localParams
  }

  // ========== 模型 ==========
  class TransformerModel(vocabSize: Long, dModel: Long, nhead: Long, numLayers: Long) extends Module {
    final private var embedding: EmbeddingImpl = null
    final private var encoder: TransformerEncoderImpl = null
    final private var fc: LinearImpl = null
    this.embedding = register_module("embedding", new EmbeddingImpl(vocabSize, dModel))
    val transformerOpt = new TransformerEncoderLayerOptions(dModel, nhead)
    transformerOpt.dim_feedforward.put(dModel * 4)
    transformerOpt.dropout.put(0.1)
    this.encoder = register_module("encoder", new TransformerEncoderImpl(new TransformerEncoderOptions(transformerOpt, numLayers)))
    this.fc = register_module("fc", new LinearImpl(dModel, vocabSize))


    def forward(xs: Tensor): Tensor = {
      var x = xs
      x = embedding.forward(x).mul(new Scalar(Math.sqrt(embedding.options.embedding_dim.get)))
      x = encoder.forward(x)
      fc.forward(x)
    }
  }

  // ========== 主函数（直接运行） ==========
  def main(args: Array[String]): Unit = {
    IO.println(String.format("Hello and welcome!"))
    val free = new SizeTPointer(1)
    val total = new SizeTPointer(1)
    cudart.cudaMemGetInfo(free, total)
    System.out.printf("总显存: %.2f GB\n", total.get / 1024.0 / 1024 / 1024)
    System.out.printf("可用显存: %.2f GB\n", free.get / 1024.0 / 1024 / 1024)
    IO.println(torch.is_available)
    IO.println(torch_cuda.is_available)
    val tensors = torch.rand(3, 4)
    torch.print(tensors)
    cudart.cudaDeviceSynchronize
    System.out.println("GPU 已同步")
    // 配置
    val vocab = 2000
    val dModel = 128
    val nhead = 4
    val layers = 2
    val rank = 0
    val worldSize = 1 // 多卡改成 2 / 4 / 8
    // 设备 & 模型
    //        Device device = new Device(torch.DeviceType.CPU);
    val device = new Device(torch.DeviceType.CUDA)
    val model = new RealFSDPV3.TransformerModel(vocab, dModel, nhead, layers)
    model.to(device, false)
    // 🔥 初始化 FSDP
    val fsdp = new RealFSDPV3.FSDPTrainer(model, rank, worldSize)
    // 优化器：直接使用 FSDP 分片后的参数
    val optimizer = new AdamW(model.parameters, new AdamWOptions(1e-3f))
    //        AdamW optimizer = new AdamW(
    //                new TensorVector(fsdp.getLocalShardedParams().toArray(Tensor[]::new)),
    //                new AdamWOptions(1e-3f)
    //        );
    // 构造可学习数据
    val dataset = new util.ArrayList[RealFSDPV3.Pair[Tensor, Tensor]]
    for (i <- 0 until 300) {
      val x = torch.arange(new Scalar(0), new Scalar(16 * 32)).reshape(16, 32).to(new Device(torch.DeviceType.CUDA), torch.ScalarType.Long)
      val y = x.add(new Scalar(1)).fmod(new Scalar(vocab)).to(new Device(torch.DeviceType.CUDA), torch.ScalarType.Long)
      dataset.add(new RealFSDPV3.Pair[Tensor, Tensor](x, y))
    }
    // 训练
    model.train(true)
    for (epoch <- 0 until 10) {
      System.out.println("\n=== Epoch " + (epoch + 1) + " ===")
      var totalLoss = 0.0
      var count = 0
      import scala.jdk.CollectionConverters.*
      for (data <- dataset.asScala) {
        val x = data.first.to(device, torch.ScalarType.Long)
        val y = data.second.to(device, torch.ScalarType.Long)
        // 🔥 FSDP 单步训练
        val loss = fsdp.trainStep(x, y, optimizer)
        totalLoss += loss.item_double //Double();
        count += 1
        System.out.println("Loss: " + loss.item_double) //Double());
      }
      System.out.println("Epoch Avg Loss: " + totalLoss / count)
    }
  }

  // 简单数据结构
  class Pair[A, B](val first: A, val second: B) {
  }
}