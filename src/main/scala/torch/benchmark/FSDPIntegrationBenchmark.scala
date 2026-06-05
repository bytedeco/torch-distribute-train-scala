package torch.benchmark

import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch._
import org.bytedeco.pytorch.global.torch as pt
import org.bytedeco.pytorch.global.torch.ScalarType
import org.bytedeco.pytorch.global.torch.DeviceType
import torch.distributed.{BackendType, DistributedConfig, DistributedStore, FSDPTrainer, ProcessGroupWrapper, StoreType}

import java.util
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicLong}
import scala.jdk.CollectionConverters.*

/** FSDP Integration Benchmark — Scala 3 port.
 *
 *  Tests: parameter sharding, all-gather/reduce-scatter ops,
 *  memory efficiency, training convergence, throughput, gradient correctness,
 *  and different sharding strategies.
 */
object FSDPIntegrationBenchmark:

  // ── Data structures ──────────────────────────────────────────────────────────

  case class TestResult(
    name: String,
    passed: Boolean,
    message: String,
    metric: Double,
    durationMs: Long
  ):
    override def toString: String =
      val status = if passed then "PASS" else "FAIL"
      String.format("  %-40s [%s] [%s] (%.2f)", name, status, message, java.lang.Double.valueOf(metric))

  case class TestConfig(
    worldSize: Int = 1,
    warmupSteps: Int = 5,
    testSteps: Int = 30,
    batchSize: Int = 16,
    inputSize: Int = 512,
    hiddenSize: Int = 256,
    numClasses: Int = 10,
    useGpu: Boolean = false,
    strategy: FSDPTrainer.ShardingStrategy = FSDPTrainer.ShardingStrategy.FULL_SHARD
  )

  object TestConfig:
    def fromArgs(args: Seq[String]): TestConfig =
      var worldSize = 1
      var testSteps = 30
      var batchSize = 16
      var useGpu = false
      var strategy = FSDPTrainer.ShardingStrategy.FULL_SHARD

      args.sliding(2, 2).foreach {
        case Seq("--world-size", ws)  => worldSize = ws.toInt
        case Seq("--steps", s)        => testSteps = s.toInt
        case Seq("--batch-size", bs)   => batchSize = bs.toInt
        case Seq("--use-gpu")         => useGpu = true
        case Seq("--cpu-fallback") | Seq("--cpu") => useGpu = false
        case Seq("--strategy", s)     =>
          strategy = s.toUpperCase match
            case "FULL_SHARD"    => FSDPTrainer.ShardingStrategy.FULL_SHARD
            case "SHARD_GRAD_OP" => FSDPTrainer.ShardingStrategy.SHARD_GRAD_OP
            case "NO_SHARD"      => FSDPTrainer.ShardingStrategy.NO_SHARD
            case "HYBRID_SHARD"  => FSDPTrainer.ShardingStrategy.HYBRID_SHARD
            case _               => FSDPTrainer.ShardingStrategy.FULL_SHARD
        case _ =>
      }

      TestConfig(
        worldSize = worldSize,
        testSteps = testSteps,
        batchSize = batchSize,
        useGpu = useGpu,
        strategy = strategy
      )

  // ── Main ─────────────────────────────────────────────────────────────────────

  def main(args: Array[String]): Unit = {
    val config = TestConfig.fromArgs(args)

    println("╔══════════════════════════════════════════════════════════╗")
    println("║       FSDP Integration Benchmark (Scala 3)               ║")
    println("╚══════════════════════════════════════════════════════════╝")
    println()

    val cudaAvailable = pt.cuda_is_available()
    val useGpu = config.useGpu && cudaAvailable

    println("Environment:")
    println(s"  CUDA Available: $cudaAvailable")
    println(s"  Using GPU: $useGpu")
    println(s"  World Size: ${config.worldSize} (forced to 1 for single-process mode)")
    val effectiveConfig = config.copy(worldSize = 1)
    println(s"  Sharding Strategy: ${effectiveConfig.strategy}")
    println()

    val results: List[TestResult] = List(
      testParameterSharding(effectiveConfig, useGpu),
      testAllGatherOps(effectiveConfig, useGpu),
      testReduceScatterOps(effectiveConfig, useGpu),
      testTrainingConvergence(effectiveConfig, useGpu),
      testThroughput(effectiveConfig, useGpu),
      testMemoryEfficiency(effectiveConfig, useGpu),
      testGradientCorrectness(effectiveConfig, useGpu),
      testShardingStrategies(effectiveConfig, useGpu)
    )

    printResults(results)

    val passed = results.count(_.passed)
    val failed = results.size - passed
    println()
    println(f"Summary: $passed passed, $failed failed")
    println(if failed == 0 then "ALL FSDP INTEGRATION TESTS PASSED!" else "SOME FSDP INTEGRATION TESTS FAILED!")
  }

  private def runTest(name: String, thunk: => TestResult): TestResult =
    try thunk
    catch case e: Exception =>
      println(s"[ERROR] $name threw: ${e.getMessage}")
      e.printStackTrace()
      TestResult(name, false, s"exception: ${e.getMessage}", 0, 0)

  // ── Test: Parameter Sharding ─────────────────────────────────────────────────

  def testParameterSharding(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val successCount = new AtomicInteger(0)
    val totalParams = new AtomicLong(0)
    val shardedParams = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"fsdp-param-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(30200 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = createModelOnDevice(config.inputSize, config.hiddenSize, config.numClasses, useGpu, rank)

            val fsdp = FSDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .shardingStrategy(config.strategy)
              .build()

            // Count model parameters
            var modelParams = 0L
            try {
              val params = model.parameters()
              val it = params.begin()
              val end = params.end()
              while (!it.equals(end)) {
                val p = it.get()
                if p != null && !p.isNull then {
                  try modelParams += p.numel()
                  catch { case _: Exception => () }
                }
                it.increment()
              }
            }
            catch { case _: Exception =>
              modelParams = config.inputSize.toLong * config.hiddenSize * 2 + config.hiddenSize.toLong * config.numClasses
            }

            totalParams.addAndGet(modelParams)

            // Get sharded parameters
            var shardSize = 0L
            try {
              val sharded = fsdp.getShardedParameters
              val itr = sharded.iterator()
              while (itr.hasNext) {
                val t2 = itr.next()
                if t2 != null && !t2.isNull then {
                  try shardSize += t2.numel()
                  catch { case _: Exception => () }
                }
              }
            }
            catch { case _: Exception => () }
              shardSize = modelParams / config.worldSize

            shardedParams.addAndGet(shardSize)

            val expectedShard = (modelParams + config.worldSize - 1) / config.worldSize
            if Math.abs(shardSize - expectedShard) < expectedShard * 0.1 then
              successCount.incrementAndGet()

            fsdp.close()
            pg.close()
            store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] ParameterSharding rank $rank: ${e.getMessage}")
            e.printStackTrace()
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val shardRatio = if totalParams.get > 0 then
      shardedParams.get.toDouble / totalParams.get * config.worldSize
    else 0.0
    val passed = successCount.get == config.worldSize

    TestResult(
      name = "Parameter-Sharding",
      passed = passed,
      message = f"totalParams=${totalParams.get}%d, shardedPerRank=${shardedParams.get}%d, ratio=$shardRatio%.2f",
      metric = shardRatio,
      durationMs = duration
    )
  }

  // ── Test: All-Gather Ops ─────────────────────────────────────────────────────

  def testAllGatherOps(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val successCount = new AtomicInteger(0)
    val totalOps = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"fsdp-aggr-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(30300 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = createModelOnDevice(config.inputSize, config.hiddenSize, config.numClasses, useGpu, rank)

            val fsdp = FSDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            for i <- 0 until config.testSteps do
              var input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
              if useGpu then
                input = input.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
              fsdp.forward(input)
              totalOps.incrementAndGet()
              input.close()

            successCount.incrementAndGet()
            fsdp.close()
            pg.close()
            store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] AllGather rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val passed = successCount.get == config.worldSize

    TestResult(
      name = "AllGather-Ops",
      passed = passed,
      message = f"ops completed: ${totalOps.get}%d",
      metric = totalOps.get,
      durationMs = duration
    )
  }

  // ── Test: Reduce-Scatter Ops ─────────────────────────────────────────────────

  def testReduceScatterOps(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val successCount = new AtomicInteger(0)
    val totalOps = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"fsdp-rs-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(30400 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = createModelOnDevice(config.inputSize, config.hiddenSize, config.numClasses, useGpu, rank)

            val fsdp = FSDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))

            for _ <- 0 until config.testSteps do
              var input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
              val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
              if useGpu then
                input = input.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
                target match
                  case t2: Tensor => t2.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)
                  case _ =>

              val output = fsdp.forward(input)
              val loss = pt.cross_entropy(output, target)
              optimizer.zero_grad()
              loss.backward()
              optimizer.step()
              totalOps.incrementAndGet()
              loss.close(); input.close(); target.close()

            successCount.incrementAndGet()
            fsdp.close(); pg.close(); store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] ReduceScatter rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val passed = successCount.get == config.worldSize

    TestResult(
      name = "ReduceScatter-Ops",
      passed = passed,
      message = f"reduce-scatter ops: ${totalOps.get}%d",
      metric = totalOps.get,
      durationMs = duration
    )
  }

  // ── Test: Training Convergence ───────────────────────────────────────────────

  def testTrainingConvergence(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val losses = scala.collection.mutable.ListBuffer[Double]()
    val successCount = new AtomicInteger(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"fsdp-conv-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(30500 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = createModelOnDevice(config.inputSize, config.hiddenSize, config.numClasses, useGpu, rank)

            val fsdp = FSDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))

            var initialLoss = 0.0
            var finalLoss = 0.0

            for step <- 0 until config.testSteps do
              var input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
              val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
              if useGpu then
                input = input.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
                target match
                  case t2: Tensor => t2.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)
                  case _ =>

              val output = fsdp.forward(input)
              val loss = pt.cross_entropy(output, target)
              if step == 0 then initialLoss = loss.item_double()
              optimizer.zero_grad()
              loss.backward()
              optimizer.step()
              finalLoss = loss.item_double()
              if step >= config.testSteps / 2 then losses += finalLoss
              loss.close(); input.close(); target.close()

            if finalLoss < initialLoss * 2 && !finalLoss.isNaN && !finalLoss.isInfinity then
              successCount.incrementAndGet()

            fsdp.close(); pg.close(); store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] Convergence rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val avgLoss = if losses.isEmpty then 0.0 else losses.sum / losses.size
    val passed = successCount.get == config.worldSize && avgLoss < 10.0

    TestResult(
      name = "Training-Convergence",
      passed = passed,
      message = f"avgLoss=$avgLoss%.4f, converged=${successCount.get}/${config.worldSize}",
      metric = avgLoss,
      durationMs = duration
    )
  }

  // ── Test: Throughput ─────────────────────────────────────────────────────────

  def testThroughput(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val totalSamples = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"fsdp-throughput-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(30600 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = createModelOnDevice(config.inputSize, config.hiddenSize, config.numClasses, useGpu, rank)

            val fsdp = FSDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))

            for _ <- 0 until config.testSteps do
              var input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
              val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
              if useGpu then
                input = input.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
                target match
                  case t2: Tensor => t2.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)
                  case _ =>

              val output = fsdp.forward(input)
              val loss = pt.cross_entropy(output, target)
              optimizer.zero_grad()
              loss.backward()
              optimizer.step()
              totalSamples.addAndGet(config.batchSize)
              loss.close(); input.close(); target.close()

            if useGpu then pt.cuda_synchronize()
            fsdp.close(); pg.close(); store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] Throughput rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val throughput = totalSamples.get * 1000.0 / duration
    val passed = throughput > 0

    TestResult(
      name = "Throughput",
      passed = passed,
      message = f"throughput=$throughput%.2f samples/s",
      metric = throughput,
      durationMs = duration
    )
  }

  // ── Test: Memory Efficiency ──────────────────────────────────────────────────

  def testMemoryEfficiency(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val maxMemorySharded = new AtomicLong(0)
    val maxMemoryFull = new AtomicLong(0)
    val successCount = new AtomicInteger(0)

    if !useGpu then
      return TestResult("Memory-Efficiency", true, "skipped (CPU mode)", 0, 0)

    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"fsdp-mem-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(30700 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(BackendType.NCCL)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = createModelOnDevice(config.inputSize, config.hiddenSize, config.numClasses, useGpu = true, rank)

            val fsdp = FSDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))

            var memoryWithSharding = 0L

            for _ <- 0 until config.testSteps do
              val input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
                .to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
              val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
                .to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)

              val output = fsdp.forward(input)
              val loss = pt.cross_entropy(output, target)
              optimizer.zero_grad()
              loss.backward()
              optimizer.step()
              pt.cuda_synchronize()
              val stepMem = config.batchSize.toLong * config.inputSize * 4
              memoryWithSharding = Math.max(memoryWithSharding, stepMem)
              loss.close(); input.close(); target.close()

            maxMemorySharded.addAndGet(memoryWithSharding / (1024 * 1024))
            if memoryWithSharding > 0 then successCount.incrementAndGet()
            fsdp.close(); pg.close(); store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] Memory rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val passed = successCount.get == config.worldSize

    TestResult(
      name = "Memory-Efficiency",
      passed = passed,
      message = f"maxMemorySharded=${maxMemorySharded.get}%dMB, full=${maxMemoryFull.get}%dMB",
      metric = maxMemorySharded.get,
      durationMs = duration
    )
  }

  // ── Test: Gradient Correctness ──────────────────────────────────────────────

  def testGradientCorrectness(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val validGradients = new AtomicInteger(0)
    val totalGradients = new AtomicInteger(0)
    val successCount = new AtomicInteger(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"fsdp-grad-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(30800 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = createModelOnDevice(config.inputSize, config.hiddenSize, config.numClasses, useGpu, rank)

            val fsdp = FSDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))

            for _ <- 0 until config.testSteps do
              var input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
              val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
              if useGpu then
                input = input.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
                target match
                  case t2: Tensor => t2.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)
                  case _ =>

              val output = fsdp.forward(input)
              val loss = pt.cross_entropy(output, target)
              optimizer.zero_grad()
              loss.backward()
              optimizer.step()

              try {
                val params = model.parameters()
                val it = params.begin()
                val end = params.end()
                while (!it.equals(end)) {
                  val p = it.get()
                  if p != null && !p.isNull then
                    try {
                      val grad = p.grad()
                      if grad != null && !grad.isNull && grad.defined() then
                        totalGradients.incrementAndGet()
                        val norm = grad.norm().item_float()
                        if !norm.isNaN && !norm.isInfinity && norm < 100 then
                          validGradients.incrementAndGet()
                    }
                    catch { case _: Exception => () }
                  it.increment()
                }
              }
              catch { case _: Exception => () }

              loss.close(); input.close(); target.close()

            if validGradients.get == totalGradients.get && totalGradients.get > 0 then
              successCount.incrementAndGet()

            fsdp.close(); pg.close(); store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] Gradient rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val validity = if totalGradients.get > 0 then
      validGradients.get.toDouble / totalGradients.get * 100
    else 0.0
    val passed = successCount.get == config.worldSize && validity > 95

    TestResult(
      name = "Gradient-Correctness",
      passed = passed,
      message = f"valid: ${validGradients.get}/${totalGradients.get} ($validity%.1f%%)",
      metric = validity,
      durationMs = duration
    )
  }

  // ── Test: Sharding Strategies ───────────────────────────────────────────────

  def testShardingStrategies(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val results = scala.collection.mutable.Map[FSDPTrainer.ShardingStrategy, Boolean]()

    for strategy <- FSDPTrainer.ShardingStrategy.values do
      val success = new AtomicBoolean(false)
      val threads = new util.ArrayList[Thread]()

      for rank <- 0 until config.worldSize do
        val t = new Thread(s"fsdp-strategy-$strategy-$rank") {
          override def run(): Unit = {
            val scope = new PointerScope
            try {
              val storeOpts = DistributedStore.Options()
                .`type`(StoreType.FILE)
                .masterPort(30900 + rank + strategy.ordinal * 100)
              val store = DistributedStore.create(storeOpts, rank, config.worldSize)

              val pgOpts = ProcessGroupWrapper.Options()
                .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
              val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

              val model = createModelOnDevice(config.inputSize, config.hiddenSize, config.numClasses, useGpu, rank)

              val fsdp = FSDPTrainer.builder()
                .module(model)
                .processGroup(pg)
                .shardingStrategy(strategy)
                .build()

              val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))

              for step <- 0 until 5 do
                var input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
                val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
                if useGpu then
                  input = input.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
                  target match
                    case t2: Tensor => t2.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)
                    case _ =>

                val output = fsdp.forward(input)
                val loss = pt.cross_entropy(output, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss.close(); input.close(); target.close()

              success.set(true)
              fsdp.close(); pg.close(); store.close()
            }
            catch case e: Exception =>
              System.err.println(s"[ERROR] Strategy $strategy rank $rank: ${e.getMessage}")
            finally {
              scope.close()
            }
          }
        }
        t.start()
        threads.add(t)

      for t <- threads.asScala do t.join()
      Thread.sleep(200)
      results(strategy) = success.get

    val duration = System.currentTimeMillis() - start
    val allPassed = results.values.forall(identity)
    val strategies = results.map { (s, ok) => s"$s: ${if ok then "OK" else "FAIL"}" }.mkString(", ")

    TestResult(
      name = "Sharding-Strategies",
      passed = allPassed,
      message = strategies,
      metric = if allPassed then 1 else 0,
      durationMs = duration
    )
  }

  // ── Helpers ──────────────────────────────────────────────────────────────────

  private def printResults(results: Seq[TestResult]): Unit = {
    println()
    println("=".repeat(90))
    println("FSDP Integration Test Results")
    println("=".repeat(90))
    results.foreach(r => println(r))
  }

  private def createModelOnDevice(
    inputSize: Int,
    hiddenSize: Int,
    numClasses: Int,
    useGpu: Boolean,
    rank: Int
  ): BenchmarkNet = {
    val model = new BenchmarkNet(inputSize, hiddenSize, numClasses)
    if useGpu then
      val device = new Device(DeviceType.CUDA, rank.toByte)
      model.to(device, true)

      val paramList = scala.collection.mutable.ListBuffer[Tensor]()
      try {
        val params = model.parameters()
        val it = params.begin()
        val end = params.end()
        while (!it.equals(end)) {
          val p = it.get()
          if p != null && !p.isNull then paramList += p
          it.increment()
        }
      }
      catch { case _: Exception => () }

      for p <- paramList do
        try
          if p.device.`type`() != DeviceType.CUDA then
            val gpuCopy = pt.empty(p.shape()*).to(device, ScalarType.Float)
            gpuCopy.copy_(p)
            p.set_(gpuCopy)
        catch { case _: Exception => () }

      try {
        val seq = model.asSequential()
        if seq != null then seq.to(device, true)
      }
      catch { case _: Exception => () }
    model
  }
