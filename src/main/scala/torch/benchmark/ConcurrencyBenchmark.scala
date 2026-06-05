package torch.benchmark

//package torch.benchmark
//
//import org.bytedeco.pytorch._
//import org.bytedeco.pytorch.global.torch as pt
//import torch.{BenchmarkNet, SimpleNet}
//
//import java.util
//import java.util.concurrent._
//import java.util.concurrent.atomic.AtomicInteger
//
///** ConcurrencyBenchmark - Bingfa Ceshi Taojian */
//class ConcurrencyBenchmark {
//
//  class ConcurrencyResult(
//    val name: String,
//    val passed: Boolean,
//    val completed: Int,
//    val errors: Int,
//    val durationMs: Long,
//    val throughput: Double
//  ) {
//    override def toString: String =
//      f"${"%-40s".format(name)} $passed [$completed%d/$errors%d] ${durationMs}%d ms ${throughput}%.2f ops/s"
//  }
//
//  /** Test duochong yemian jisuan */
//  def testMultiThreadedMatmul(): ConcurrencyResult = {
//    val start = System.currentTimeMillis()
//    val completed = new AtomicInteger(0)
//    val errors = new AtomicInteger(0)
//
//    val executor: ExecutorService = Executors.newFixedThreadPool(Runtime.getRuntime.availableProcessors())
//    val tasks = new util.ArrayList[Callable[Void]]()
//
//    val iterations = 100
//    var t = 0
//    while (t < Runtime.getRuntime.availableProcessors()) {
//      tasks.add(() => {
//        val scope = new PointerScope()
//        try {
//          var i = 0
//          while (i < iterations) {
//            val a = pt.randn(Array(500, 500))
//            val b = pt.randn(Array(500, 500))
//            val c = pt.matmul(a, b)
//
//            if (!c.norm().item_float().isNaN) {
//              completed.incrementAndGet()
//            }
//
//            c.close()
//            a.close()
//            b.close()
//            i += 1
//          }
//        } catch {
//          case _: Exception => errors.incrementAndGet()
//        } finally {
//          scope.close()
//        }
//        null
//      })
//      t += 1
//    }
//
//    executor.invokeAll(tasks)
//    executor.shutdown()
//    executor.awaitTermination(5, TimeUnit.MINUTES)
//
//    val duration = System.currentTimeMillis() - start
//    val throughput = completed.get * 1000.0 / duration
//
//    new ConcurrencyResult("MultiThreaded-Matmul", errors.get == 0, completed.get, errors.get, duration, throughput)
//  }
//
//  /** Test bingfa mo xing xunlian */
//  def testParallelModelTraining(): ConcurrencyResult = {
//    val start = System.currentTimeMillis()
//    val completed = new AtomicInteger(0)
//    val errors = new AtomicInteger(0)
//
//    val executor: ExecutorService = Executors.newFixedThreadPool(4)
//    val tasks = new util.ArrayList[Callable[Void]]()
//
//    var t = 0
//    while (t < 4) {
//      tasks.add(() => {
//        val scope = new PointerScope()
//        try {
//          val model = new BenchmarkNet(512, 256, 10)
//          val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))
//
//          var i = 0
//          while (i < 50) {
//            val input = pt.randn(Array(32, 512))
//            val target = pt.randint(10, Array(32))
//
//            val output = model.forward(input)
//            val loss = pt.cross_entropy(output, target)
//
//            optimizer.zero_grad()
//            loss.backward()
//            optimizer.step()
//
//            if (!loss.item_float().isNaN && !loss.item_float().isInfinite) {
//              completed.incrementAndGet()
//            }
//
//            loss.close()
//            input.close()
//            target.close()
//            i += 1
//          }
//
//          model.close()
//        } catch {
//          case _: Exception => errors.incrementAndGet()
//        } finally {
//          scope.close()
//        }
//        null
//      })
//      t += 1
//    }
//
//    executor.invokeAll(tasks)
//    executor.shutdown()
//    executor.awaitTermination(5, TimeUnit.MINUTES)
//
//    val duration = System.currentTimeMillis() - start
//    val throughput = completed.get * 1000.0 / duration
//
//    new ConcurrencyResult("Parallel-Model-Training", errors.get == 0, completed.get, errors.get, duration, throughput)
//  }
//
//  /** Test duozhong caozuo bingfa */
//  def testConcurrentTensorOps(): ConcurrencyResult = {
//    val start = System.currentTimeMillis()
//    val completed = new AtomicInteger(0)
//    val errors = new AtomicInteger(0)
//
//    val executor: ExecutorService = Executors.newFixedThreadPool(8)
//    val tasks = new util.ArrayList[Callable[Void]]()
//
//    var t = 0
//    while (t < 8) {
//      val opType = t % 4
//      tasks.add(() => {
//        val scope = new PointerScope()
//        try {
//          var i = 0
//          while (i < 25) {
//            opType match {
//              case 0 =>
//                val a = pt.randn(Array(1000, 1000))
//                val b = pt.randn(Array(1000, 1000))
//                val c = pt.matmul(a, b)
//                if (!c.norm().item_float().isNaN) completed.incrementAndGet()
//                c.close(); a.close(); b.close()
//              case 1 =>
//                val a = pt.randn(Array(1000, 1000))
//                val s = pt.sum(a)
//                if (!s.item_float().isNaN) completed.incrementAndGet()
//                s.close(); a.close()
//              case 2 =>
//                val a = pt.randn(Array(1000, 1000))
//                val b = pt.relu(a)
//                if (!b.norm().item_float().isNaN) completed.incrementAndGet()
//                b.close(); a.close()
//              case _ =>
//                val a = pt.randn(Array(1000, 1000))
//                val b = pt.softmax(a, 1)
//                if (!b.norm().item_float().isNaN) completed.incrementAndGet()
//                b.close(); a.close()
//            }
//            i += 1
//          }
//        } catch {
//          case _: Exception => errors.incrementAndGet()
//        } finally {
//          scope.close()
//        }
//        null
//      })
//      t += 1
//    }
//
//    executor.invokeAll(tasks)
//    executor.shutdown()
//    executor.awaitTermination(5, TimeUnit.MINUTES)
//
//    val duration = System.currentTimeMillis() - start
//    val throughput = completed.get * 1000.0 / duration
//
//    new ConcurrencyResult("Concurrent-Tensor-Ops", errors.get == 0, completed.get, errors.get, duration, throughput)
//  }
//
//  /** Test bingfa youhuaqi caozuo */
//  def testConcurrentOptimizerSteps(): ConcurrencyResult = {
//    val start = System.currentTimeMillis()
//    val completed = new AtomicInteger(0)
//    val errors = new AtomicInteger(0)
//
//    val executor: ExecutorService = Executors.newFixedThreadPool(4)
//    val tasks = new util.ArrayList[Callable[Void]]()
//
//    var t = 0
//    while (t < 4) {
//      tasks.add(() => {
//        val scope = new PointerScope()
//        try {
//          val model = new BenchmarkNet(512, 256, 10)
//          val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))
//
//          var i = 0
//          while (i < 100) {
//            val input = pt.randn(Array(32, 512))
//            val target = pt.randint(10, Array(32))
//
//            val output = model.forward(input)
//            val loss = pt.cross_entropy(output, target)
//
//            optimizer.zero_grad()
//            loss.backward()
//            optimizer.step()
//
//            if (!loss.item_float().isNaN) {
//              completed.incrementAndGet()
//            }
//
//            loss.close()
//            input.close()
//            target.close()
//            i += 1
//          }
//
//          model.close()
//        } catch {
//          case _: Exception => errors.incrementAndGet()
//        } finally {
//          scope.close()
//        }
//        null
//      })
//      t += 1
//    }
//
//    executor.invokeAll(tasks)
//    executor.shutdown()
//    executor.awaitTermination(5, TimeUnit.MINUTES)
//
//    val duration = System.currentTimeMillis() - start
//    val throughput = completed.get * 1000.0 / duration
//
//    new ConcurrencyResult("Concurrent-Optimizer-Steps", errors.get == 0, completed.get, errors.get, duration, throughput)
//  }
//
//  def run(): util.List[ConcurrencyResult] = {
//    val results = new util.ArrayList[ConcurrencyResult]()
//
//    println("╔════════════════════════════════════════════════════════╗")
//    println("║       Concurrency Benchmark Suite                         ║")
//    println("╚════════════════════════════════════════════════════════╝")
//    println()
//
//    println("Ceshi: Duo Xian Cheng Ju Zhen Yun Suan")
//    results.add(testMultiThreadedMatmul())
//
//    println("Ceshi: Bing Fa Mo Xing Xun Lian")
//    results.add(testParallelModelTraining())
//
//    println("Ceshi: Bing Fa Zhang Liang Cao Zuo")
//    results.add(testConcurrentTensorOps())
//
//    println("Ceshi: Bing Fa You Hua Qi Bu Zhou")
//    results.add(testConcurrentOptimizerSteps())
//
//    println()
//    println("=" * 80)
//    println("Concurrency Benchmark Results")
//    println("=" * 80)
//    println()
//
//    val itr = results.iterator()
//    while (itr.hasNext) {
//      println(itr.next().toString)
//    }
//
//    println()
//
//    var allPassed = true
//    val resultsItr = results.iterator()
//    while (resultsItr.hasNext) {
//      if (!resultsItr.next().passed) allPassed = false
//    }
//
//    if (allPassed) {
//      println("ALL CONCURRENCY TESTS PASSED!")
//    } else {
//      println("SOME CONCURRENCY TESTS FAILED!")
//    }
//
//    results
//  }
//
//  def main(args: Array[String]): Unit = {
//    val benchmark = new ConcurrencyBenchmark()
//    val results = benchmark.run()
//
//    var allPassed = true
//    val itr = results.iterator()
//    while (itr.hasNext) {
//      if (!itr.next().passed) allPassed = false
//    }
//
//    System.exit(if (allPassed) 0 else 1)
//  }
//}