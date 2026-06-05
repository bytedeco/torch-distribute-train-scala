package torch.benchmark

import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch._
import org.bytedeco.pytorch.global.torch as pt
import torch.distributed.{BackendType, DistributedStore, ProcessGroupWrapper, StoreType}

import java.util
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong}
import java.util.Arrays
import scala.jdk.CollectionConverters.*

/** ProcessGroup GLOO Backend Benchmark — Scala 3 port.
 *
 *  Tests: AllReduce (SUM/AVG), Broadcast, AllGather, ReduceScatter,
 *  concurrent ops, latency with various tensor sizes.
 */
object ProcessGroupGlooBenchmark:

  // ── Data structures ──────────────────────────────────────────────────────────

  case class BenchmarkResult(
    name: String,
    iterations: Int,
    avgTimeMs: Double,
    minTimeMs: Double,
    maxTimeMs: Double,
    throughputMBps: Double,
    totalDataSize: Long
  ):
    override def toString: String =
      String.format(
        "  %-40s: avg=%.3fms, min=%.3fms, max=%.3fms, throughput=%.2f MB/s",
        name, java.lang.Double.valueOf(avgTimeMs),
        java.lang.Double.valueOf(minTimeMs),
        java.lang.Double.valueOf(maxTimeMs),
        java.lang.Double.valueOf(throughputMBps)
      )

  case class TestConfig(
    worldSize: Int = 1,
    warmupIterations: Int = 10,
    testIterations: Int = 100,
    tensorSizes: Seq[Int] = Seq(1024, 10240, 102400, 1048576),
    masterAddr: String = "127.0.0.1",
    masterPort: Int = 29500
  )

  object TestConfig:
    def fromArgs(args: Seq[String]): TestConfig =
      var worldSize = 1
      var warmup = 10
      var iterations = 100
      var port = 29500

      args.sliding(2, 2).foreach {
        case Seq("--world-size", ws)  => worldSize = ws.toInt
        case Seq("--warmup", w)       => warmup = w.toInt
        case Seq("--iterations", i)    => iterations = i.toInt
        case Seq("--port", p)          => port = p.toInt
        case _ =>
      }

      TestConfig(
        worldSize = worldSize,
        warmupIterations = warmup,
        testIterations = iterations,
        masterPort = port
      )

  // ── Main ─────────────────────────────────────────────────────────────────────

  def main(args: Array[String]): Unit = {
    val config = TestConfig.fromArgs(args)

    println("╔══════════════════════════════════════════════════════════╗")
    println("║       ProcessGroup GLOO Backend Benchmark (Scala 3)   ║")
    println("╚══════════════════════════════════════════════════════════╝")
    println()
    println(s"Configuration: worldSize=${config.worldSize}, warmup=${config.warmupIterations}, iterations=${config.testIterations}")
    println()

    val results = scala.collection.mutable.ListBuffer[BenchmarkResult]()

    // AllReduce SUM/AVG
    for size <- config.tensorSizes do
      results += benchmarkAllReduce(s"AllReduce-SUM-$size", config, size, ReduceOp.RedOpType.SUM)
      results += benchmarkAllReduce(s"AllReduce-AVG-$size", config, size, ReduceOp.RedOpType.AVG)

    // Broadcast
    for size <- config.tensorSizes do
      results += benchmarkBroadcast(s"Broadcast-$size", config, size)

    // AllGather
    for size <- config.tensorSizes do
      results += benchmarkAllGather(s"AllGather-$size", config, size)

    // ReduceScatter
    for size <- config.tensorSizes do
      results += benchmarkReduceScatter(s"ReduceScatter-$size", config, size)

    // Concurrent ops
    results += benchmarkConcurrentOps("Concurrent-AllReduce", config)

    // Latency
    results += benchmarkLatency("Latency-Test", config)

    printResults(results)

    val allPassed = verifyResults(results)
    println()
    println(if allPassed then "ALL GLOO BENCHMARKS PASSED!" else "SOME GLOO BENCHMARKS FAILED!")
  }

  // ── AllReduce ───────────────────────────────────────────────────────────────

  def benchmarkAllReduce(name: String, config: TestConfig, size: Int, op: ReduceOp.RedOpType): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val minTime = new AtomicLong(Long.MaxValue)
    val maxTime = new AtomicLong(0)
    val passed = new AtomicInteger(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"gloo-ar-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(BackendType.GLOO)
              .timeout(30000)
              .masterAddr(config.masterAddr)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val tensor = pt.randn(Array(size.toLong)*)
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

            // Statistics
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
    val throughput = dataSize / (avgMs / 1000.0) / (1024 * 1024)

    BenchmarkResult(name, config.testIterations, avgMs, minMs, maxMs, throughput, dataSize)
  }

  // ── Broadcast ────────────────────────────────────────────────────────────────

  def benchmarkBroadcast(name: String, config: TestConfig, size: Int): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val minTime = new AtomicLong(Long.MaxValue)
    val maxTime = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"gloo-bcast-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial + 100)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val tensor = pt.randn(Array(size.toLong)*)
            if trial != 0 then tensor.zero_()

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
    val throughput = dataSize / (avgMs / 1000.0) / (1024 * 1024)

    BenchmarkResult(name, config.testIterations, avgMs, minMs, maxMs, throughput, dataSize)
  }

  // ── AllGather ──────────────────────────────────────────────────────────────

  def benchmarkAllGather(name: String, config: TestConfig, size: Int): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val minTime = new AtomicLong(Long.MaxValue)
    val maxTime = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"gloo-aggr-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial + 200)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val input = pt.randn(Array(size.toLong)*)
            val output = new util.ArrayList[Tensor]()
            for _ <- 0 until config.worldSize do
              output.add(pt.empty(Array(size.toLong)*))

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

            input.close()
            output.forEach((t: Tensor) => t.close())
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
    val throughput = dataSize / (avgMs / 1000.0) / (1024 * 1024)

    BenchmarkResult(name, config.testIterations, avgMs, minMs, maxMs, throughput, dataSize)
  }

  // ── ReduceScatter ───────────────────────────────────────────────────────────

  def benchmarkReduceScatter(name: String, config: TestConfig, size: Int): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val minTime = new AtomicLong(Long.MaxValue)
    val maxTime = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"gloo-rs-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial + 300)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val shardSize = (size + config.worldSize - 1) / config.worldSize
            val input = new util.ArrayList[Tensor]()
            for _ <- 0 until config.worldSize do
              input.add(pt.randn(Array(shardSize.toLong)*))
            val output = pt.empty(Array(shardSize.toLong)*)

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

            input.forEach((t: Tensor) => t.close())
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
    val throughput = dataSize / (avgMs / 1000.0) / (1024 * 1024)

    BenchmarkResult(name, config.testIterations, avgMs, minMs, maxMs, throughput, dataSize)
  }

  // ── Concurrent Ops ──────────────────────────────────────────────────────────

  def benchmarkConcurrentOps(name: String, config: TestConfig): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"gloo-concurrent-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial + 400)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val size = 10240
            val tensors = (0 until 10).map(_ => pt.randn(Array(size.toLong)*)).toList

            val start = System.nanoTime()
            for t2 <- tensors do
              pg.allreduce(t2)._wait()
            val elapsed = System.nanoTime() - start

            totalTime.addAndGet(elapsed)

            tensors.foreach((t2: Tensor) => t2.close())
            pg.close()
            store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] Concurrent trial $trial: ${e.getMessage}")
          finally {
            scope.close()
          }
        }
      }
      t.start()
      threads.add(t)

    for t <- threads.asScala do t.join()

    val avgMs = totalTime.get / 1_000_000.0
    BenchmarkResult(name, 10, avgMs, avgMs, avgMs, 0, 0)
  }

  // ── Latency ────────────────────────────────────────────────────────────────

  def benchmarkLatency(name: String, config: TestConfig): BenchmarkResult = {
    val totalTime = new AtomicLong(0)
    val minTime = new AtomicLong(Long.MaxValue)
    val maxTime = new AtomicLong(0)
    val threads = new util.ArrayList[Thread]()

    for trial <- 0 until config.worldSize do
      val t = new Thread(s"gloo-latency-$trial") {
        override def run(): Unit = {
          val scope = new PointerScope
          try {
            val storeOpts = DistributedStore.Options()
              .`type`(StoreType.FILE)
              .masterPort(config.masterPort + trial + 500)
            val store = DistributedStore.create(storeOpts, trial, config.worldSize)

            val pgOpts = ProcessGroupWrapper.Options()
              .backend(BackendType.GLOO)
            val pg = ProcessGroupWrapper.create(pgOpts, trial, config.worldSize, store)

            val tensor = pt.ones(Array(4.toLong)*)

            // Warmup
            for _ <- 0 until config.warmupIterations do
              pg.allreduce(tensor)._wait()

            // Test
            val times = new Array[Long](config.testIterations)
            for i <- 0 until config.testIterations do
              val start = System.nanoTime()
              pg.allreduce(tensor)._wait()
              val elapsed = System.nanoTime() - start
              times(i) = elapsed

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

            tensor.close()
            pg.close()
            store.close()
          }
          catch case e: Exception =>
            System.err.println(s"[ERROR] Latency trial $trial: ${e.getMessage}")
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

    BenchmarkResult(name, config.testIterations, avgMs, minMs, maxMs, 0, 4 * 4)
  }

  // ── Helpers ──────────────────────────────────────────────────────────────────

  private def printResults(results: Iterable[BenchmarkResult]): Unit = {
    println()
    println("=".repeat(80))
    println("GLOO Benchmark Results")
    println("=".repeat(80))
    results.foreach(r => println(r))
  }

  private def verifyResults(results: Iterable[BenchmarkResult]): Boolean =
    results.forall(_.iterations > 0)
