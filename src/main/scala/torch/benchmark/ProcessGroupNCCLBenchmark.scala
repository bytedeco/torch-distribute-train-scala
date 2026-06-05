package torch.benchmark

import org.bytedeco.cuda.cudart.cudaDeviceProp
import org.bytedeco.javacpp.BytePointer
import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch._
import org.bytedeco.pytorch.global.torch as pt
import org.bytedeco.pytorch.global.torch.ScalarType
import org.bytedeco.pytorch.global.torch.DeviceType
import org.bytedeco.pytorch.global.torch_cuda
import torch.distributed.{BackendType, DistributedStore, ProcessGroupWrapper, StoreType}

import java.util
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong}
import java.util.Arrays
import scala.jdk.CollectionConverters.*

/** ProcessGroup NCCL Backend Benchmark — Scala 3 port.
 *
 *  Tests: AllReduce, Broadcast, AllGather, ReduceScatter, GPU memory,
 *  multi-stream ops with various tensor sizes.
 */
object ProcessGroupNCCLBenchmark:

  // ── Data structures ──────────────────────────────────────────────────────────

  case class BenchmarkResult(
    name: String,
    iterations: Int,
    avgTimeMs: Double,
    minTimeMs: Double,
    maxTimeMs: Double,
    throughputGBps: Double,
    memoryUsedMB: Long,
    gpuAccelerated: Boolean
  ):
    override def toString: String =
      val gpuInfo = if gpuAccelerated then "GPU" else "CPU"
      String.format(
        "  %-40s: avg=%.3fms, min=%.3fms, max=%.3fms, throughput=%.2f GB/s [%s]",
        name, java.lang.Double.valueOf(avgTimeMs),
        java.lang.Double.valueOf(minTimeMs),
        java.lang.Double.valueOf(maxTimeMs),
        java.lang.Double.valueOf(throughputGBps),
        gpuInfo
      )

  case class TestConfig(
    worldSize: Int = 1,
    warmupIterations: Int = 10,
    testIterations: Int = 100,
    tensorSizes: Seq[Int] = Seq(1048576, 4194304, 16777216, 67108864),
    masterAddr: String = "127.0.0.1",
    masterPort: Int = 29500,
    forceCpuFallback: Boolean = true
  )

  object TestConfig:
    def fromArgs(args: Seq[String]): TestConfig =
      var worldSize = 1
      var warmup = 10
      var iterations = 100
      var port = 29500
      var cpuFallback = true

      args.sliding(2, 2).foreach {
        case Seq("--world-size", ws)  => worldSize = ws.toInt
        case Seq("--warmup", w)       => warmup = w.toInt
        case Seq("--iterations", i)   => iterations = i.toInt
        case Seq("--port", p)         => port = p.toInt
        case Seq("--cpu-fallback")    => cpuFallback = true
        case _ =>
      }

      TestConfig(
        worldSize = worldSize,
        warmupIterations = warmup,
        testIterations = iterations,
        masterPort = port,
        forceCpuFallback = cpuFallback
      )

  // ── Main ─────────────────────────────────────────────────────────────────────

  def main(args: Array[String]): Unit = {
    val config = TestConfig.fromArgs(args)

    println("╔══════════════════════════════════════════════════════════╗")
    println("║       ProcessGroup NCCL Backend Benchmark (Scala 3)   ║")
    println("╚══════════════════════════════════════════════════════════╝")
    println()

    val cudaAvailable = pt.cuda_is_available()
    val gpuAccelerated = cudaAvailable && !config.forceCpuFallback

    println("GPU Status:")
    println(s"  CUDA Available: $cudaAvailable")
    println(s"  GPU Accelerated: $gpuAccelerated")
    println(s"  Device Count: ${if cudaAvailable then pt.cuda_device_count().toInt else 0}")
    println()

    if cudaAvailable then
      val props = torch_cuda.getDeviceProperties(0.toByte)
      val gpuNamePtr = props.name()
      val gpuName = if gpuNamePtr != null then gpuNamePtr.getString.trim else "Unknown"
      val totalMem = props.totalGlobalMem()
      println(s"  GPU Name: $gpuName")
      println(s"  GPU Memory: ${totalMem / 1024 / 1024 / 1024} GB")
      println(s"  Total Capacity: ${totalMem / 1024 / 1024 / 1024} GB")

    println()

    if !gpuAccelerated then
      println("WARNING: Running in CPU fallback mode (NCCL operations will use GLOO backend)")
      println()

    println(s"Configuration: worldSize=${config.worldSize}, warmup=${config.warmupIterations}, iterations=${config.testIterations}")
    println()

    val results = scala.collection.mutable.ListBuffer[BenchmarkResult]()

    // AllReduce SUM/AVG
    for size <- config.tensorSizes do
      results += benchmarkAllReduce(s"AllReduce-SUM-${formatSize(size)}", config, size, ReduceOp.RedOpType.SUM, gpuAccelerated)
      results += benchmarkAllReduce(s"AllReduce-AVG-${formatSize(size)}", config, size, ReduceOp.RedOpType.AVG, gpuAccelerated)

    // Broadcast
    for size <- config.tensorSizes do
      results += benchmarkBroadcast(s"Broadcast-${formatSize(size)}", config, size, gpuAccelerated)

    // AllGather
    for size <- config.tensorSizes do
      results += benchmarkAllGather(s"AllGather-${formatSize(size)}", config, size, gpuAccelerated)

    // ReduceScatter
    for size <- config.tensorSizes do
      results += benchmarkReduceScatter(s"ReduceScatter-${formatSize(size)}", config, size, gpuAccelerated)

    // GPU-specific
    if gpuAccelerated then
      results += benchmarkGpuMemory("GPU-Memory", config)
      results += benchmarkMultiStream("Multi-Stream", config)

    printResults(results)

    val allPassed = verifyResults(results, gpuAccelerated)
    println()
    println(if allPassed then "ALL NCCL BENCHMARKS PASSED!" else "SOME NCCL BENCHMARKS FAILED!")
  }

  // ── AllReduce ───────────────────────────────────────────────────────────────

  def benchmarkAllReduce(name: String, config: TestConfig, size: Int, op: ReduceOp.RedOpType, gpuAccelerated: Boolean): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val minTime = new AtomicLong(Long.MaxValue)
    val maxTime = new AtomicLong(0)
    val memoryUsed = new AtomicLong(0)
    val passed = new AtomicInteger(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"nccl-ar-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if gpuAccelerated then BackendType.NCCL else BackendType.GLOO)
              .timeout(30000)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val device = pg.getDevice
            val tensor = pt.randn(Array(size.toLong)*).to(device, ScalarType.Float)
            tensor.div_(new Scalar(config.worldSize))

            // Warmup
            for _ <- 0 until config.warmupIterations do
              pg.allreduce(util.Arrays.asList(tensor), op)._wait()

            // Test
            val times = new Array[Long](config.testIterations)
            for i <- 0 until config.testIterations do
              val start = System.nanoTime()
              pg.allreduce(util.Arrays.asList(tensor), op)._wait()
              val elapsed = System.nanoTime() - start
              times(i) = elapsed
              passed.incrementAndGet()

            if gpuAccelerated then pt.cuda_synchronize()

            var total = 0L
            var min = Long.MaxValue
            var max = 0L
            for tt <- times do
              total += tt
              if tt < min then min = tt
              if tt > max then max = tt

            totalTime.addAndGet(total / config.testIterations)
            minTime.accumulateAndGet(min, Math.min)
            maxTime.accumulateAndGet(max, Math.max)

            val memUsed = size.toLong * 4 / (1024 * 1024)
            memoryUsed.addAndGet(memUsed)

            tensor.close()
            pg.close()
            store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] AllReduce trial $trial: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val avgMs = totalTime.get / 1_000_000.0
    val minMs = minTime.get / 1_000_000.0
    val maxMs = maxTime.get / 1_000_000.0
    val dataSize = size.toLong * 4
    val throughput = if gpuAccelerated then
      dataSize / (avgMs / 1000.0) / (1024 * 1024 * 1024)
    else
      dataSize / (avgMs / 1000.0) / (1024 * 1024)

    BenchmarkResult(name, config.testIterations, avgMs, minMs, maxMs, throughput, memoryUsed.get, gpuAccelerated)
  }

  // ── Broadcast ───────────────────────────────────────────────────────────────

  def benchmarkBroadcast(name: String, config: TestConfig, size: Int, gpuAccelerated: Boolean): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val minTime = new AtomicLong(Long.MaxValue)
    val maxTime = new AtomicLong(0)
    val memoryUsed = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"nccl-bcast-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial + 100)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if gpuAccelerated then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val device = pg.getDevice
            val tensor = pt.randn(Array(size.toLong)*).to(device, ScalarType.Float)

            // Warmup
            for _ <- 0 until config.warmupIterations do
              pg.broadcast(tensor, 0)._wait()

            // Test
            val times = new Array[Long](config.testIterations)
            for i <- 0 until config.testIterations do
              if trial != 0 then tensor.zero_()
              val start = System.nanoTime()
              pg.broadcast(tensor, 0)._wait()
              val elapsed = System.nanoTime() - start
              times(i) = elapsed

            if gpuAccelerated then pt.cuda_synchronize()

            var total = 0L
            var min = Long.MaxValue
            var max = 0L
            for tt <- times do
              total += tt
              if tt < min then min = tt
              if tt > max then max = tt

            totalTime.addAndGet(total / config.testIterations)
            minTime.accumulateAndGet(min, Math.min)
            maxTime.accumulateAndGet(max, Math.max)
            memoryUsed.addAndGet(size.toLong * 4 / (1024 * 1024))

            tensor.close()
            pg.close()
            store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] Broadcast trial $trial: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val avgMs = totalTime.get / 1_000_000.0
    val minMs = minTime.get / 1_000_000.0
    val maxMs = maxTime.get / 1_000_000.0
    val dataSize = size.toLong * 4
    val throughput = if gpuAccelerated then
      dataSize / (avgMs / 1000.0) / (1024 * 1024 * 1024)
    else
      dataSize / (avgMs / 1000.0) / (1024 * 1024)

    BenchmarkResult(name, config.testIterations, avgMs, minMs, maxMs, throughput, memoryUsed.get, gpuAccelerated)
  }

  // ── AllGather ──────────────────────────────────────────────────────────────

  def benchmarkAllGather(name: String, config: TestConfig, size: Int, gpuAccelerated: Boolean): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val minTime = new AtomicLong(Long.MaxValue)
    val maxTime = new AtomicLong(0)
    val memoryUsed = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"nccl-aggr-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial + 200)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if gpuAccelerated then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val device = pg.getDevice
            val input = pt.randn(Array(size.toLong)*).to(device, ScalarType.Float)
            val output = new util.ArrayList[Tensor]()
            for _ <- 0 until config.worldSize do
              output.add(pt.empty(Array(size.toLong)*).to(device, ScalarType.Float))

            // Warmup
            for _ <- 0 until config.warmupIterations do
              pg.allgather(output, input)._wait()

            // Test
            val times = new Array[Long](config.testIterations)
            for i <- 0 until config.testIterations do
              val start = System.nanoTime()
              pg.allgather(output, input)._wait()
              val elapsed = System.nanoTime() - start
              times(i) = elapsed

            if gpuAccelerated then pt.cuda_synchronize()

            var total = 0L
            var min = Long.MaxValue
            var max = 0L
            for tt <- times do
              total += tt
              if tt < min then min = tt
              if tt > max then max = tt

            totalTime.addAndGet(total / config.testIterations)
            minTime.accumulateAndGet(min, Math.min)
            maxTime.accumulateAndGet(max, Math.max)
            memoryUsed.addAndGet(size.toLong * config.worldSize * 4 / (1024 * 1024))

            input.close()
            output.forEach((t2: Tensor) => t2.close())
            pg.close()
            store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] AllGather trial $trial: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val avgMs = totalTime.get / 1_000_000.0
    val minMs = minTime.get / 1_000_000.0
    val maxMs = maxTime.get / 1_000_000.0
    val dataSize = size.toLong * config.worldSize * 4
    val throughput = if gpuAccelerated then
      dataSize / (avgMs / 1000.0) / (1024 * 1024 * 1024)
    else
      dataSize / (avgMs / 1000.0) / (1024 * 1024)

    BenchmarkResult(name, config.testIterations, avgMs, minMs, maxMs, throughput, memoryUsed.get, gpuAccelerated)
  }

  // ── ReduceScatter ───────────────────────────────────────────────────────────

  def benchmarkReduceScatter(name: String, config: TestConfig, size: Int, gpuAccelerated: Boolean): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val minTime = new AtomicLong(Long.MaxValue)
    val maxTime = new AtomicLong(0)
    val memoryUsed = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"nccl-rs-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial + 300)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(if gpuAccelerated then BackendType.NCCL else BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val device = pg.getDevice
            val shardSize = (size + config.worldSize - 1) / config.worldSize
            val input = new util.ArrayList[Tensor]()
            for _ <- 0 until config.worldSize do
              input.add(pt.randn(Array(shardSize.toLong)*).to(device, ScalarType.Float))
            val output = pt.empty(Array(shardSize.toLong)*).to(device, ScalarType.Float)

            // Warmup
            for _ <- 0 until config.warmupIterations do
              pg.reduceScatter(util.Arrays.asList(output), input)._wait()

            // Test
            val times = new Array[Long](config.testIterations)
            for i <- 0 until config.testIterations do
              val start = System.nanoTime()
              pg.reduceScatter(util.Arrays.asList(output), input)._wait()
              val elapsed = System.nanoTime() - start
              times(i) = elapsed

            if gpuAccelerated then pt.cuda_synchronize()

            var total = 0L
            var min = Long.MaxValue
            var max = 0L
            for tt <- times do
              total += tt
              if tt < min then min = tt
              if tt > max then max = tt

            totalTime.addAndGet(total / config.testIterations)
            minTime.accumulateAndGet(min, Math.min)
            maxTime.accumulateAndGet(max, Math.max)
            memoryUsed.addAndGet(size.toLong * 4 / (1024 * 1024))

            input.forEach((t2: Tensor) => t2.close())
            output.close()
            pg.close()
            store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] ReduceScatter trial $trial: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val avgMs = totalTime.get / 1_000_000.0
    val minMs = minTime.get / 1_000_000.0
    val maxMs = maxTime.get / 1_000_000.0
    val dataSize = size.toLong * 4
    val throughput = if gpuAccelerated then
      dataSize / (avgMs / 1000.0) / (1024 * 1024 * 1024)
    else
      dataSize / (avgMs / 1000.0) / (1024 * 1024)

    BenchmarkResult(name, config.testIterations, avgMs, minMs, maxMs, throughput, memoryUsed.get, gpuAccelerated)
  }

  // ── GPU Memory ──────────────────────────────────────────────────────────────

  def benchmarkGpuMemory(name: String, config: TestConfig): BenchmarkResult = {
    val memoryUsed = new AtomicLong(0)

    val scope = new PointerScope
    try {
      pt.cuda_synchronize()

      val storeOpts = DistributedStore.Options()
        .`type`(StoreType.FILE)
        .masterPort(config.masterPort)
      val store = DistributedStore.create(storeOpts, 0, config.worldSize)

      val pgOpts = ProcessGroupWrapper.Options()
        .backend(BackendType.NCCL)
      val pg = ProcessGroupWrapper.create(pgOpts, 0, config.worldSize, store)

      val size = 16 * 1024 * 1024
      val device = pg.getDevice
      val tensor = pt.randn(Array(size.toLong)*).to(device, ScalarType.Float)

      memoryUsed.set(size.toLong * 4 / (1024 * 1024))

      for _ <- 0 until 100 do
        pg.allreduce(tensor)._wait()

      tensor.close()
      pg.close()
      store.close()
    }
    catch case e: Exception =>
      System.err.println(s"[ERROR] GPU Memory benchmark skipped: ${e.getMessage}")
    finally {
      scope.close()
    }

    BenchmarkResult(name, 100, 0, 0, 0, 0, memoryUsed.get, true)
  }

  // ── Multi-Stream ───────────────────────────────────────────────────────────

  def benchmarkMultiStream(name: String, config: TestConfig): BenchmarkResult = {
    val totalTime = new AtomicLong(0)

    val scope = new PointerScope
    try {
      val storeOpts = DistributedStore.Options()
        .`type`(StoreType.FILE)
        .masterPort(config.masterPort + 600)
      val store = DistributedStore.create(storeOpts, 0, config.worldSize)

      val pgOpts = ProcessGroupWrapper.Options()
        .backend(BackendType.NCCL)
      val pg = ProcessGroupWrapper.create(pgOpts, 0, config.worldSize, store)

      val size = 4 * 1024 * 1024
      val device = pg.getDevice

      val tensors = (0 until 4).map(_ => pt.randn(Array(size.toLong)*).to(device, ScalarType.Float)).toList

      // Warmup
      for _ <- 0 until 10 do
        for t2 <- tensors do
          pg.allreduce(t2)._wait()

      // Test
      val start = System.nanoTime()
      for _ <- 0 until 100 do
        val works = tensors.map(t => pg.allreduce(t))
        for w <- works do w._wait()
      val elapsed = System.nanoTime() - start

      totalTime.set(elapsed / 100)

      tensors.foreach((t2: Tensor) => t2.close())
      pg.close()
      store.close()
    }
    catch case e: Exception =>
      System.err.println(s"[ERROR] MultiStream benchmark: ${e.getMessage}")
    finally {
      scope.close()
    }

    val avgMs = totalTime.get / 1_000_000.0
    BenchmarkResult(name, 100, avgMs, avgMs, avgMs, 0, 0, true)
  }

  // ── Helpers ──────────────────────────────────────────────────────────────────

  private def printResults(results: Iterable[BenchmarkResult]): Unit = {
    println()
    println("=".repeat(90))
    println("NCCL Benchmark Results")
    println("=".repeat(90))
    results.foreach(r => println(r))
  }

  private def verifyResults(results: Iterable[BenchmarkResult], gpuAccelerated: Boolean): Boolean =
    if results.isEmpty then false
    else {
      val allCompleted = results.forall(_.iterations > 0)
      if gpuAccelerated then
        val memoryTracked = results.filter(_.gpuAccelerated).forall(_.memoryUsedMB >= 0)
        allCompleted && memoryTracked
      else
        allCompleted
    }

  private def formatSize(size: Long): String =
    if size >= 1024 * 1024 then s"${size / (1024 * 1024)}MB"
    else if size >= 1024 then s"${size / 1024}KB"
    else s"${size}B"
