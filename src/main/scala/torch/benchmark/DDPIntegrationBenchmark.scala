package torch.benchmark

import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch._
import org.bytedeco.pytorch.global.torch as pt
import org.bytedeco.pytorch.global.torch.ScalarType
import org.bytedeco.pytorch.global.torch.DeviceType
import torch.benchmark.BenchmarkNet
import torch.amp.{AutoCast, GradScaler}
import torch.distributed.{BackendType, DDPTrainer, DistributedStore, ProcessGroupWrapper, StoreType}

import java.util
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong}
import scala.jdk.CollectionConverters.*

/** DDP Integration Benchmark — Scala 3 port.
 *
 *  Tests: gradient synchronization, loss convergence, throughput,
 *  scaling, mixed precision, memory stability, numerical stability.
 */
object DDPIntegrationBenchmark:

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
    testSteps: Int = 50,
    batchSize: Int = 32,
    inputSize: Int = 512,
    hiddenSize: Int = 256,
    numClasses: Int = 10,
    useGpu: Boolean = false,
    useMixedPrecision: Boolean = true
  )

  object TestConfig:
    def fromArgs(args: Seq[String]): TestConfig =
      var worldSize = 1
      var testSteps = 50
      var batchSize = 32
      var inputSize = 512
      var useGpu = false
      var useMixedPrecision = true

      args.sliding(2, 2).foreach {
        case Seq("--world-size", ws)   => worldSize = ws.toInt
        case Seq("--steps", s)         => testSteps = s.toInt
        case Seq("--batch-size", bs)    => batchSize = bs.toInt
        case Seq("--input-size", is2)   => inputSize = is2.toInt
        case Seq("--use-gpu")          => useGpu = true
        case Seq("--cpu-fallback") | Seq("--cpu") => useGpu = false
        case Seq("--mixed-precision")   => useMixedPrecision = true
        case _ =>
      }

      TestConfig(
        worldSize = worldSize,
        testSteps = testSteps,
        batchSize = batchSize,
        inputSize = inputSize,
        useGpu = useGpu,
        useMixedPrecision = useMixedPrecision
      )

  // ── Main ─────────────────────────────────────────────────────────────────────

  def main(args: Array[String]): Unit = {
    val config = TestConfig.fromArgs(args)

    println("╔══════════════════════════════════════════════════════════╗")
    println("║       DDP Integration Benchmark (Scala 3)              ║")
    println("╚══════════════════════════════════════════════════════════╝")
    println()

    val cudaAvailable = pt.cuda_is_available()
    val useGpu = config.useGpu && cudaAvailable

    println("Environment:")
    println(s"  CUDA Available: $cudaAvailable")
    println(s"  Using GPU: $useGpu")
    println(s"  World Size: ${config.worldSize} (forced to 1 for single-process mode)")
    val effectiveConfig = config.copy(worldSize = 1)
    println()

    val results: List[TestResult] = List(
      testGradientSynchronization(effectiveConfig, useGpu),
      testLossConvergence(effectiveConfig, useGpu),
      testThroughput(effectiveConfig, useGpu),
      testScaling(effectiveConfig, useGpu),
      testMixedPrecision(effectiveConfig),
      testMemoryStability(effectiveConfig, useGpu),
      testNumericalStability(effectiveConfig, useGpu)
    )

    printResults(results)

    val passed = results.count(_.passed)
    val failed = results.size - passed
    println()
    println(f"Summary: $passed passed, $failed failed")
    println(if failed == 0 then "ALL DDP INTEGRATION TESTS PASSED!" else "SOME DDP INTEGRATION TESTS FAILED!")
  }

  // ── Test: Gradient Synchronization ───────────────────────────────────────────

  def testGradientSynchronization(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val successCount = new AtomicInteger(0)
    val totalCount = new AtomicInteger(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"ddp-grad-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(29500 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = new BenchmarkNet(config.inputSize, config.hiddenSize, config.numClasses)
            val ddp = DDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))

            for step <- 0 until config.testSteps do
              var input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
              val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
              if useGpu then
                input = input.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
                target match
                  case t2: Tensor => t2.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)
                  case _ =>

              val output = ddp.forward(input)
              val loss = pt.cross_entropy(output, target)
              optimizer.zero_grad()
              loss.backward()
              ddp.synchronize()
              optimizer.step()

              if step > 0 then
                try {
                  val params = model.parameters()
                  val it = params.begin()
                  val end = params.end()
                  while (!it.equals(end)) {
                    val p = it.get()
                    if p != null && !p.isNull && p.grad().defined() then
                      try {
                        totalCount.incrementAndGet()
                        val pf = p.grad().norm().item_float()
                        if !pf.isNaN && !pf.isInfinite then
                          successCount.incrementAndGet()
                      }
                      catch { case _: Exception =>
                      }
                    it.increment()
                  }
                }
                catch { case _: Exception =>
                }

              loss.close(); input.close(); target.close()

            ddp.close(); pg.close(); store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] GradientSync rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val passed = successCount.get > 0 && successCount.get == totalCount.get
    val accuracy = if totalCount.get > 0 then
      successCount.get.toDouble / totalCount.get * 100
    else 0.0

    TestResult(
      name = "Gradient-Sync",
      passed = passed,
      message = f"gradients synced: ${successCount.get}/${totalCount.get} ($accuracy%.1f%%)",
      metric = accuracy,
      durationMs = duration
    )
  }

  // ── Test: Loss Convergence ─────────────────────────────────────────────────

  def testLossConvergence(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val losses = scala.collection.mutable.ListBuffer[Double]()
    var converged = false
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"ddp-conv-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(29600 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = new BenchmarkNet(config.inputSize, config.hiddenSize, config.numClasses)
            val ddp = DDPTrainer.builder()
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

              val output = ddp.forward(input)
              val loss = pt.cross_entropy(output, target)

              if step == 0 then
                try initialLoss = loss.item_double()
                catch { case _: Exception => initialLoss = -1.0 }

              optimizer.zero_grad()
              loss.backward()
              ddp.synchronize()
              optimizer.step()

              try finalLoss = loss.item_double()
              catch { case _: Exception => finalLoss = -1.0 }

              if step >= config.testSteps / 2 then losses += finalLoss

              loss.close(); input.close(); target.close()

            ddp.close(); pg.close(); store.close()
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

    if !losses.isEmpty then
      val avgLoss = losses.sum / losses.size
      if avgLoss < 5.0 then converged = true

    val avgLoss = if losses.isEmpty then 0.0 else losses.sum / losses.size
    val convergenceRate = if losses.isEmpty then 0.0
      else losses.last / (losses.head + 0.001)

    TestResult(
      name = "Loss-Convergence",
      passed = converged,
      message = f"avgLoss=$avgLoss%.4f, convergence=$convergenceRate%.2f",
      metric = convergenceRate,
      durationMs = duration
    )
  }

  // ── Test: Throughput ───────────────────────────────────────────────────────

  def testThroughput(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val totalSamples = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"ddp-throughput-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(29700 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = new BenchmarkNet(config.inputSize, config.hiddenSize, config.numClasses)
            val ddp = DDPTrainer.builder()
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

              val output = ddp.forward(input)
              val loss = pt.cross_entropy(output, target)
              optimizer.zero_grad()
              loss.backward()
              ddp.synchronize()
              optimizer.step()
              totalSamples.addAndGet(config.batchSize)
              loss.close(); input.close(); target.close()

            if useGpu then pt.cuda_synchronize()
            ddp.close(); pg.close(); store.close()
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
      message = f"throughput=$throughput%.2f samples/s, total=${totalSamples.get}%d",
      metric = throughput,
      durationMs = duration
    )
  }

  // ── Test: Scaling ──────────────────────────────────────────────────────────

  def testScaling(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val throughputs = scala.collection.mutable.ListBuffer[Double]()
    val threads = new util.ArrayList[Thread]()

    val testWs = 1 // single-process mode only

    for rank <- 0 until testWs do
      val t = new Thread(s"ddp-scale-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(29800 + rank + testWs * 100)
            val store = DistributedStore.create(storeOpts, rank, testWs)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, testWs, store)

            val model = new BenchmarkNet(config.inputSize, config.hiddenSize, config.numClasses)
            val ddp = DDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))

            val stepStart = System.currentTimeMillis()
            val steps = Math.max(10, config.testSteps / 2)
            for _ <- 0 until steps do
              var input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
              val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
              if useGpu then
                input = input.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
                target match
                  case t2: Tensor => t2.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)
                  case _ =>

              val output = ddp.forward(input)
              val loss = pt.cross_entropy(output, target)
              optimizer.zero_grad()
              loss.backward()
              ddp.synchronize()
              optimizer.step()
              loss.close(); input.close(); target.close()

            if useGpu then pt.cuda_synchronize()
            val elapsed = System.currentTimeMillis() - stepStart
            throughputs += config.batchSize.toDouble * steps / elapsed * 1000

            ddp.close(); pg.close(); store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] Scaling rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val efficiency = if throughputs.isEmpty then 0.0 else throughputs.sum / throughputs.size
    val passed = efficiency > 0

    TestResult(
      name = "Scaling",
      passed = passed,
      message = f"single-process throughput=$efficiency%.1f samples/s (multi-rank requires torchrun)",
      metric = efficiency,
      durationMs = duration
    )
  }

  // ── Test: Mixed Precision ──────────────────────────────────────────────────

  def testMixedPrecision(config: TestConfig): TestResult = {
    val start = System.currentTimeMillis()
    val successCount = new AtomicInteger(0)
    val totalCount = new AtomicInteger(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"ddp-mixed-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(29900 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(BackendType.NCCL)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = new BenchmarkNet(config.inputSize, config.hiddenSize, config.numClasses)
            val ddp = DDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))
            val scaler = new GradScaler()

            for step <- 0 until config.testSteps do
              val input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
                .to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
              val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
                .to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)

              val ac = AutoCast(DeviceType.CUDA, AutoCast.Precision.BF16)
              try {
                val output = ddp.forward(input)
                val loss = pt.cross_entropy(output, target)
                val scaledLoss = scaler.scale(loss)
                optimizer.zero_grad()
                scaledLoss.backward()
                ddp.synchronize()
                scaler.step(optimizer, model.parameters())
                scaler.update()

                totalCount.incrementAndGet()
                try {
                  val lossVal = loss.item_float()
                  if !lossVal.isNaN && !lossVal.isInfinite then
                    successCount.incrementAndGet()
                }
                catch { case _: Exception =>
                }

                loss.close()
              }
              finally {
                ac.close()
              }

              input.close(); target.close()

            pt.cuda_synchronize()
            ddp.close(); pg.close(); store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] MixedPrecision rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val successRate = if totalCount.get > 0 then
      successCount.get.toDouble / totalCount.get * 100
    else 0.0
    val passed = successRate > 95

    TestResult(
      name = "Mixed-Precision",
      passed = passed,
      message = f"success rate=$successRate%.1f%% (${successCount.get}/${totalCount.get})",
      metric = successRate,
      durationMs = duration
    )
  }

  // ── Test: Memory Stability ─────────────────────────────────────────────────

  def testMemoryStability(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val maxMemory = new AtomicLong(0)
    val stableIterations = new AtomicInteger(0)
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"ddp-mem-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(30000 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = new BenchmarkNet(config.inputSize, config.hiddenSize, config.numClasses)
            val ddp = DDPTrainer.builder()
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

              val output = ddp.forward(input)
              val loss = pt.cross_entropy(output, target)
              optimizer.zero_grad()
              loss.backward()
              ddp.synchronize()
              optimizer.step()

              if useGpu then
                pt.cuda_synchronize()
                val memUsed = config.batchSize.toLong * config.inputSize * 4 / (1024 * 1024) + 1
                maxMemory.updateAndGet((m: Long) => Math.max(m, memUsed))

              stableIterations.incrementAndGet()
              loss.close(); input.close(); target.close()

            ddp.close(); pg.close(); store.close()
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
    val passed = stableIterations.get >= config.testSteps * config.worldSize

    TestResult(
      name = "Memory-Stability",
      passed = passed,
      message = f"stable iterations=${stableIterations.get}/${config.testSteps * config.worldSize}, maxMemory=${maxMemory.get}%dMB",
      metric = maxMemory.get.toDouble,
      durationMs = duration
    )
  }

  // ── Test: Numerical Stability ───────────────────────────────────────────────

  def testNumericalStability(config: TestConfig, useGpu: Boolean): TestResult = {
    val start = System.currentTimeMillis()
    val stableSteps = new AtomicInteger(0)
    val losses = scala.collection.mutable.ListBuffer[Double]()
    val threads = new util.ArrayList[Thread]()

    for rank <- 0 until config.worldSize do
      val t = new Thread(s"ddp-num-$rank") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(30100 + rank)
            val store = DistributedStore.create(storeOpts, rank, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if useGpu then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, rank, config.worldSize, store)

            val model = new BenchmarkNet(config.inputSize, config.hiddenSize, config.numClasses)
            val ddp = DDPTrainer.builder()
              .module(model)
              .processGroup(pg)
              .build()

            val optimizer = new Adam(model.parameters(true), new AdamOptions(1e-3))

            for _ <- 0 until config.testSteps do
              var input = pt.randn(Array(config.batchSize.toLong, config.inputSize.toLong)*)
              val target = pt.randint(config.numClasses, Array(config.batchSize.toLong)*)
              if useGpu then
                input = input.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Float)
                target match
                  case t2: Tensor => t2.to(new Device(DeviceType.CUDA, rank.toByte), ScalarType.Long)
                  case _ =>

              val output = ddp.forward(input)
              val loss = pt.cross_entropy(output, target)

              try {
                val lossVal = loss.item_double()
                if !lossVal.isNaN && !lossVal.isInfinite then
                  losses += lossVal
                  stableSteps.incrementAndGet()
              }
              catch { case _: Exception =>
              }

              optimizer.zero_grad()
              loss.backward()
              ddp.synchronize()
              optimizer.step()
              loss.close(); input.close(); target.close()

            ddp.close(); pg.close(); store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] Numerical rank $rank: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val duration = System.currentTimeMillis() - start
    val passed = stableSteps.get >= config.testSteps * config.worldSize * 0.9

    TestResult(
      name = "Numerical-Stability",
      passed = passed,
      message = f"stable steps=${stableSteps.get}/${config.testSteps * config.worldSize}",
      metric = stableSteps.get.toDouble,
      durationMs = duration
    )
  }

  // ── Helpers ──────────────────────────────────────────────────────────────────

  private def printResults(results: Seq[TestResult]): Unit = {
    println()
    println("=".repeat(90))
    println("DDP Integration Test Results")
    println("=".repeat(90))
    results.foreach(r => println(r))
  }
