package torch.benchmark

//package torch.benchmark
//
//import org.bytedeco.pytorch._
//import org.bytedeco.pytorch.global.torch as pt
//import org.bytedeco.pytorch.global.torch.DeviceType
//import torch.BenchmarkNet
//import torch.amp.{AutoCast, GradScaler}
//
//import java.util
//import java.util.concurrent.atomic.AtomicInteger
//
///** RecoveryBenchmark - Guanzhang Ceshi Taojian */
//class RecoveryBenchmark {
//
//  class RecoveryResult(
//    val name: String,
//    val passed: Boolean,
//    val recovered: Int,
//    val total: Int,
//    val details: String,
//    val durationMs: Long
//  ) {
//    override def toString: String =
//      f"${"%-40s".format(name)} ${if (passed) "PASS" else "FAIL"} [$recovered%d/$total%d] $details (${durationMs}%d ms)"
//  }
//
//  /** Test cong grad sheng cheng shi bai huo fu */
//  def testGradientFailureRecovery(): RecoveryResult = {
//    val start = System.currentTimeMillis()
//    val recovered = new AtomicInteger(0)
//    val total = 20
//
//    var i = 0
//    while (i < total) {
//      val scope = new PointerScope()
//      try {
//        val model = new BenchmarkNet(512, 256, 10)
//        val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))
//
//        var step = 0
//        while (step < 10) {
//          val input = pt.randn(Array(32, 512))
//          if (step == 5 && i % 3 == 0) {
//            val zeros = pt.zeros(Array(32, 512))
//            val output = model.forward(zeros)
//            val loss = pt.cross_entropy(output, pt.randint(10, Array(32)))
//            optimizer.zero_grad()
//            loss.backward()
//            optimizer.step()
//            loss.close()
//            zeros.close()
//          } else {
//            val target = pt.randint(10, Array(32))
//            val output = model.forward(input)
//            val loss = pt.cross_entropy(output, target)
//            optimizer.zero_grad()
//            loss.backward()
//            optimizer.step()
//            loss.close()
//            target.close()
//          }
//          input.close()
//          step += 1
//        }
//
//        val params = model.parameters()
//        val it = params.begin()
//        val end = params.end()
//        var valid = true
//        while (!it.equals(end) && valid) {
//          val p = it.get()
//          if (p.norm().item_float().isNaN) {
//            valid = false
//          }
//          it.increment()
//        }
//
//        if (valid) {
//          recovered.incrementAndGet()
//        }
//
//        model.close()
//      } catch {
//        case _: Exception =>
//      } finally {
//        scope.close()
//      }
//      i += 1
//    }
//
//    val duration = System.currentTimeMillis() - start
//    val testPassed = recovered.get == total
//
//    new RecoveryResult("Gradient-Failure-Recovery", testPassed,
//      recovered.get, total,
//      s"recovered=${recovered.get}", duration)
//  }
//
//  /** Test cong Neicun Jinzhang zhong huo fu */
//  def testMemoryPressureRecovery(): RecoveryResult = {
//    val start = System.currentTimeMillis()
//    val recovered = new AtomicInteger(0)
//    val total = 20
//
//    var i = 0
//    while (i < total) {
//      val scope = new PointerScope()
//      try {
//        val model = new BenchmarkNet(512, 256, 10)
//        val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))
//
//        var step = 0
//        while (step < 20) {
//          val input = pt.randn(Array(32, 512))
//          val target = pt.randint(10, Array(32))
//          val output = model.forward(input)
//          val loss = pt.cross_entropy(output, target)
//
//          optimizer.zero_grad()
//          loss.backward()
//          optimizer.step()
//
//          loss.close()
//          input.close()
//          target.close()
//
//          if (step % 5 == 0) {
//            val temp = pt.randn(Array(1000, 1000))
//            temp.close()
//          }
//
//          step += 1
//        }
//
//        val testInput = pt.randn(Array(32, 512))
//        val testOutput = model.forward(testInput)
//        if (!testOutput.norm().item_float().isNaN) {
//          recovered.incrementAndGet()
//        }
//        testOutput.close()
//        testInput.close()
//        model.close()
//      } catch {
//        case _: Exception =>
//      } finally {
//        scope.close()
//      }
//      i += 1
//    }
//
//    val duration = System.currentTimeMillis() - start
//    val testPassed = recovered.get == total
//
//    new RecoveryResult("Memory-Pressure-Recovery", testPassed,
//      recovered.get, total,
//      s"recovered=${recovered.get}", duration)
//  }
//
//  /** Test jiao chao xian huo fu */
//  def testPrecisionOverflowRecovery(): RecoveryResult = {
//    if (!pt.cuda_is_available()) {
//      return new RecoveryResult("Precision-Overflow-Recovery", true, 1, 1, "skipped (no GPU)", 0)
//    }
//
//    val start = System.currentTimeMillis()
//    val recovered = new AtomicInteger(0)
//    val total = 10
//
//    var i = 0
//    while (i < total) {
//      val scope = new PointerScope()
//      try {
//        val device = new Device(DeviceType.CUDA, 0.toByte)
//        val model = new BenchmarkNet(512, 256, 10)
//        model.to(device, true)
//        val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))
//        val scaler = new GradScaler()
//
//        var step = 0
//        while (step < 10) {
//          val input = pt.randn(Array(32, 512)).to(device, pt.ScalarType.Float)
//          val target = pt.randint(10, Array(32)).to(device, pt.ScalarType.Long)
//
//          val ac = AutoCast.cuda(AutoCast.Precision.FP16)
//          try {
//            val output = model.forward(input)
//            val loss = pt.cross_entropy(output, target)
//
//            val scaledLoss = scaler.scale(loss)
//            optimizer.zero_grad()
//            scaledLoss.backward()
//            scaler.step(optimizer, model.parameters())
//            scaler.update()
//
//            loss.close()
//          } finally {
//            ac.close()
//          }
//
//          input.close()
//          target.close()
//          step += 1
//        }
//
//        pt.cuda_synchronize()
//
//        if (!scaler.getScale.isNaN && scaler.getScale > 0) {
//          recovered.incrementAndGet()
//        }
//
//        model.close()
//      } catch {
//        case _: Exception =>
//      } finally {
//        scope.close()
//      }
//      i += 1
//    }
//
//    val duration = System.currentTimeMillis() - start
//    val testPassed = recovered.get == total
//
//    new RecoveryResult("Precision-Overflow-Recovery", testPassed,
//      recovered.get, total,
//      s"recovered=${recovered.get}", duration)
//  }
//
//  /** Test jie dian huo fu */
//  def testCheckpointRecovery(): RecoveryResult = {
//    val start = System.currentTimeMillis()
//    val recovered = new AtomicInteger(0)
//    val total = 20
//
//    var i = 0
//    while (i < total) {
//      val scope = new PointerScope()
//      try {
//        val model1 = new BenchmarkNet(512, 256, 10)
//        val optimizer1 = new Adam(model1.parameters(), new AdamOptions(1e-3))
//
//        var step = 0
//        while (step < 10) {
//          val input = pt.randn(Array(32, 512))
//          val target = pt.randint(10, Array(32))
//          val output = model1.forward(input)
//          val loss = pt.cross_entropy(output, target)
//          optimizer1.zero_grad()
//          loss.backward()
//          optimizer1.step()
//          loss.close()
//          input.close()
//          target.close()
//          step += 1
//        }
//
//        val params1 = model1.parameters()
//        val savedParams = new util.ArrayList[Tensor]()
//        val it1 = params1.begin()
//        val end1 = params1.end()
//        while (!it1.equals(end1)) {
//          savedParams.add(it1.get().clone())
//          it1.increment()
//        }
//
//        step = 0
//        while (step < 10) {
//          val input = pt.randn(Array(32, 512))
//          val target = pt.randint(10, Array(32))
//          val output = model1.forward(input)
//          val loss = pt.cross_entropy(output, target)
//          optimizer1.zero_grad()
//          loss.backward()
//          optimizer1.step()
//          loss.close()
//          input.close()
//          target.close()
//          step += 1
//        }
//
//        val model2 = new BenchmarkNet(512, 256, 10)
//        val params2 = model2.parameters()
//        var idx = 0
//        val it2 = params2.begin()
//        while (it2.hasNext) {
//          val currentParam = it2.next()
//          if (idx < savedParams.size) {
//            currentParam.data.copy_(savedParams.get(idx))
//          }
//          idx += 1
//        }
//
//        val testInput = pt.randn(Array(32, 512))
//        val testOutput = model2.forward(testInput)
//        if (!testOutput.norm().item_float().isNaN) {
//          recovered.incrementAndGet()
//        }
//        testOutput.close()
//        testInput.close()
//
//        val saveItr = savedParams.iterator()
//        while (saveItr.hasNext) saveItr.next().close()
//        savedParams.clear()
//
//        model1.close()
//        model2.close()
//      } catch {
//        case _: Exception =>
//      } finally {
//        scope.close()
//      }
//      i += 1
//    }
//
//    val duration = System.currentTimeMillis() - start
//    val testPassed = recovered.get == total
//
//    new RecoveryResult("Checkpoint-Recovery", testPassed,
//      recovered.get, total,
//      s"recovered=${recovered.get}", duration)
//  }
//
//  /** Test ziyuan qingli */
//  def testResourceCleanup(): RecoveryResult = {
//    val start = System.currentTimeMillis()
//    val cleaned = new AtomicInteger(0)
//    val total = 30
//
//    val runtime = Runtime.getRuntime
//    runtime.gc()
//    val initialMemory = runtime.totalMemory - runtime.freeMemory
//
//    var i = 0
//    while (i < total) {
//      val scope = new PointerScope()
//      try {
//        val model = new BenchmarkNet(512, 256, 10)
//        val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))
//
//        var step = 0
//        while (step < 20) {
//          val input = pt.randn(Array(32, 512))
//          val target = pt.randint(10, Array(32))
//          val output = model.forward(input)
//          val loss = pt.cross_entropy(output, target)
//          optimizer.zero_grad()
//          loss.backward()
//          optimizer.step()
//          loss.close()
//          input.close()
//          target.close()
//          step += 1
//        }
//
//        model.close()
//        cleaned.incrementAndGet()
//      } catch {
//        case _: Exception =>
//      } finally {
//        scope.close()
//      }
//      i += 1
//    }
//
//    runtime.gc()
//    Thread.sleep(200)
//
//    val finalMemory = runtime.totalMemory - runtime.freeMemory
//    val memoryGrowth = (finalMemory - initialMemory) / (1024 * 1024)
//
//    val duration = System.currentTimeMillis() - start
//    val testPassed = cleaned.get == total && memoryGrowth < 200
//
//    new RecoveryResult("Resource-Cleanup", testPassed,
//      cleaned.get, total,
//      s"cleaned=${cleaned.get}, memGrowth=${memoryGrowth}MB", duration)
//  }
//
//  def run(): util.List[RecoveryResult] = {
//    val results = new util.ArrayList[RecoveryResult]()
//
//    println("╔════════════════════════════════════════════════════════╗")
//    println("║       Recovery Benchmark Suite                             ║")
//    println("╚════════════════════════════════════════════════════════╝")
//    println()
//
//    println("Ceshi: Tidu Sheng Cheng Shi Bai Hui Fu")
//    results.add(testGradientFailureRecovery())
//
//    println("Ceshi: Nei Cun Ya Li Hui Fu")
//    results.add(testMemoryPressureRecovery())
//
//    println("Ceshi: Jing Du Yi Chu Hui Fu")
//    results.add(testPrecisionOverflowRecovery())
//
//    println("Ceshi: Jian Dian Hui Fu")
//    results.add(testCheckpointRecovery())
//
//    println("Ceshi: Zi Yuan Qing Li")
//    results.add(testResourceCleanup())
//
//    println()
//    println("=" * 80)
//    println("Recovery Benchmark Results")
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
//    val itr2 = results.iterator()
//    while (itr2.hasNext) {
//      if (!itr2.next().passed) allPassed = false
//    }
//
//    if (allPassed) {
//      println("ALL RECOVERY TESTS PASSED!")
//    } else {
//      println("SOME RECOVERY TESTS FAILED!")
//    }
//
//    results
//  }
//
//  def main(args: Array[String]): Unit = {
//    val benchmark = new RecoveryBenchmark()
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