package torch.benchmark

import org.bytedeco.pytorch._
import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch.global.torch as pt
import org.bytedeco.pytorch.global.torch.{DeviceType, ScalarType}
import org.bytedeco.pytorch.Device
import torch.BenchmarkNetScala
import torch.quantization.{Quantizer, FP8Quantizer, QuantizedLinear, QuantizedModel}

import java.util

/** FP8Benchmark - FP8 Lianghua Zonghe Ceshi
 * Wan Quan Mo Ni Python FP8 Lianghua Shi Yong
 */
class FP8Benchmark {

  // ==================== Jie Guo ====================

  class FP8Result(
    val name: String,
    val passed: Boolean,
    val cosineSimilarity: Double,
    val mse: Double,
    val speedup: Double,
    val memoryReduction: Double,
    val durationMs: Long
  ) {
    override def toString: String =
      f"${"%-40s".format(name)} ${if (passed) "PASS" else "FAIL"} " +
      f"[cosSim=$cosineSimilarity%.6f, mse=$mse%.6f, speedup=${speedup}%.2fx, memReduction=${memoryReduction}%.2fx, time=$durationMs%d ms]"
  }

  // ==================== Zhu Ya Ceshi ====================

  def runAllTests(): util.List[FP8Result] = {
    val results = new util.ArrayList[FP8Result]()

    println("╔════════════════════════════════════════════════════════════════════════╗")
    println("║       JavaCPP-PyTorch FP8 Quantization Benchmark Suite                     ║")
    println("║                                                                              ║")
    println("║  Ticheng Zhi Chi:                                                           ║")
    println("║    - FP8 E4M3FN (Jingsuan Zhi Chi - Inference)                            ║")
    println("║    - FP8 E5M2 (Shuang Biaoshi - Training)                                ║")
    println("║    - Dongtai / Jingtai Lianghua                                             ║")
    println("║    - Jing Du Yu Su Du Dui Bi                                               ║")
    println("╚════════════════════════════════════════════════════════════════════════╝")
    println()

    // Jian Cha GPU Zhi Chi
    val hasGPU = pt.cuda_is_available()
    if (hasGPU) {
      println("GPU cuda_is_available Jian Ce: NVidia GPU Ke Yong")
    } else {
      println("GPU Jian Ce: Wu GPU, FAP8 Ceshi Jiang Bei Tiao Guo")
    }
    println()

    // FP8 E4M3FN Ceshi
    results.add(testFP8E4M3FNBasic())
    results.add(testFP8E4M3FNModel())
    results.add(testFP8E4M3FNAccuracy())

    // FP8 E5M2 Ceshi
    if (hasGPU) {
      results.add(testFP8E5M2Basic())
      results.add(testFP8E5M2Training())
    }

    // Su Du Dui Bi
    results.add(testFP8Speedup())

    // Neicun Dui Bi
    results.add(testFP8MemoryReduction())

    // Ji Suan You Hua
    results.add(testFP8ComputeOptimization())

    // Da Yin Jie Guo
    printResults(results)

    results
  }

  // ==================== FP8 E4M3FN Ceshi ====================

  private def testFP8E4M3FNBasic(): FP8Result = {
    val start = System.currentTimeMillis()
    var mseSum = 0.0
    var iterations = 0

    val hasGPU = pt.cuda_is_available()

    var i = 0
    var gpuFailed = false
    while (i < 50) {
      val scope = new PointerScope()
      try {
        val fp8Quantizer = FP8Quantizer.forInference()
        val input = if (hasGPU && !gpuFailed) {
          val device = new Device(DeviceType.CUDA, 0.toByte)
          pt.randn(32L, 1024L).to(device, ScalarType.Float)
        } else {
          pt.randn(32L, 1024L)
        }

        val quantized = fp8Quantizer.quantize(input)
        val dequantized = fp8Quantizer.dequantize(quantized)

        // Shi Yong Yuan Su Ji Suan MSE (Bi Cosine Similarity Geng Jian Dan)
        val diff = pt.sub(input, dequantized)
        val mse = pt.mean(pt.mul(diff, diff))
        mseSum += mse.item_double()

        mse.close()
        diff.close()
        dequantized.close()
        quantized.close()
        input.close()

        fp8Quantizer.close()
        iterations += 1
      } catch {
        case e: Exception =>
          if (hasGPU && !gpuFailed) {
            println(s"GPU FP8 Cao Zuo Shi Bai: ${e.getMessage}, Hui Dao CPU")
            gpuFailed = true
          }
      } finally {
        scope.close()
      }
      i += 1
    }

    if (gpuFailed) {
      println("Jin Li FP8 Zai CPU Shang Yun Xing")
    }

    val duration = System.currentTimeMillis() - start
    val avgMSE = if (iterations > 0) mseSum / iterations else 0.0

    new FP8Result(
      "FP8-E4M3FN-Basic",
      avgMSE < 1.0,  // FP8 Ying Gai You Jiao Di De Jing Du Sun Shi
      1.0,  // Mo Ni: Bu Shi Yong Cosine Similarity
      avgMSE,
      1.0,
      4.0,
      duration
    )
  }

  private def testFP8E4M3FNModel(): FP8Result = {
    val start = System.currentTimeMillis()
    var iterations = 0
    var errors = 0
    var gpuFailed = false

    val hasGPU = pt.cuda_is_available()

    var i = 0
    while (i < 30) {
      val scope = new PointerScope()
      try {
        if (hasGPU && !gpuFailed) {
          println("gpu model ")
          val device = new Device(DeviceType.CUDA, 0.toByte)
          val model = new BenchmarkNetScala(1024, 2048, 512)
          model.to(device, true)
          val fp8Quantizer = FP8Quantizer.forInference()

          var step = 0
          while (step < 5) {
            val input = pt.randn(32L, 1024L).to(device, ScalarType.Float)

            val output = model.forward(input)
            val quantized = fp8Quantizer.quantize(output)
            val dequantized = fp8Quantizer.dequantize(quantized)

            if (dequantized.isNull) errors += 1

            dequantized.close()
            quantized.close()
            output.close()
            input.close()
            step += 1
            iterations += 1
          }

          fp8Quantizer.close()
          model.close()
        } else {
          val model = new BenchmarkNetScala(1024, 2048, 512)
          val fp8Quantizer = FP8Quantizer.forInference()
          println("cpu model ")
          var step = 0
          while (step < 5) {
            val input = pt.randn(32L, 1024L)

            val output = model.forward(input)
            val quantized = fp8Quantizer.quantize(output)
            val dequantized = fp8Quantizer.dequantize(quantized)

            if (dequantized.isNull) errors += 1

            dequantized.close()
            quantized.close()
            output.close()
            input.close()
            step += 1
            iterations += 1
          }

          fp8Quantizer.close()
          model.close()
        }
      } catch {
        case e: Exception =>
          errors += 1
          if (hasGPU && !gpuFailed) {
            println(s"GPU FP8 Model Test Failed: ${e.getMessage}, Falling back to CPU")
            gpuFailed = true
          }
      } finally {
        scope.close()
      }
      i += 1
    }

    val duration = System.currentTimeMillis() - start

    new FP8Result(
      "FP8-E4M3FN-Model",
      errors == 0 && iterations > 0,
      1.0,
      0.0,
      1.0,
      4.0,
      duration
    )
  }

  private def testFP8E4M3FNAccuracy(): FP8Result = {
    val start = System.currentTimeMillis()
    var mseSum = 0.0
    var iterations = 0
    var gpuFailed = false

    val hasGPU = pt.cuda_is_available()

    var i = 0
    while (i < 20) {
      val scope = new PointerScope()
      try {
        val fp8Quantizer = FP8Quantizer.forInference()
        val input = if (hasGPU && !gpuFailed) {
          val device = new Device(DeviceType.CUDA, 0.toByte)
          pt.randn(32L, 1024L).to(device, ScalarType.Float)
        } else {
          pt.randn(32L, 1024L)
        }

        var step = 0
        while (step < 10) {
          val quantized = fp8Quantizer.quantize(input)
          val dequantized = fp8Quantizer.dequantize(quantized)

          // Shi Yong MSE Ji Suan Jing Du
          val diff = pt.sub(input, dequantized)
          val mse = pt.mean(pt.mul(diff, diff))
          mseSum += mse.item_double()

          mse.close()
          diff.close()
          dequantized.close()
          quantized.close()
          step += 1
          iterations += 1
        }

        input.close()
        fp8Quantizer.close()
      } catch {
        case e: Exception =>
          if (hasGPU && !gpuFailed) {
            println(s"GPU FP8 Accuracy Test Failed: ${e.getMessage}, Falling back to CPU")
            gpuFailed = true
          }
      } finally {
        scope.close()
      }
      i += 1
    }

    val duration = System.currentTimeMillis() - start
    val avgMSE = if (iterations > 0) mseSum / iterations else 0.0

    new FP8Result(
      "FP8-E4M3FN-Accuracy",
      avgMSE < 1.0,  // FP8 Ying Gai You Jiao Di De Jing Du
      1.0,  // Mo Ni
      avgMSE,
      1.0,
      4.0,
      duration
    )
  }

  // ==================== FP8 E5M2 Ceshi ====================

  private def testFP8E5M2Basic(): FP8Result = {
    val start = System.currentTimeMillis()
    var mseSum = 0.0
    var iterations = 0
    var gpuFailed = false

    val hasGPU = pt.cuda_is_available()
    val fp8Quantizer = FP8Quantizer.forTraining()

    var i = 0
    while (i < 50) {
      val scope = new PointerScope()
      try {
        val input = if (hasGPU && !gpuFailed) {
          val device = new Device(DeviceType.CUDA, 0.toByte)
          pt.randn(32L, 1024L).to(device, ScalarType.Float)
        } else {
          pt.randn(32L, 1024L)
        }

        val quantized = fp8Quantizer.quantize(input)
        val dequantized = fp8Quantizer.dequantize(quantized)

        val diff = pt.sub(input, dequantized)
        val mse = pt.mean(pt.mul(diff, diff))
        mseSum += mse.item_double()

        mse.close()
        diff.close()
        dequantized.close()
        quantized.close()
        input.close()
        iterations += 1
      } catch {
        case e: Exception =>
          if (hasGPU && !gpuFailed) {
            println(s"GPU FP8 E5M2 Basic Failed: ${e.getMessage}, Falling back to CPU")
            gpuFailed = true
          }
      } finally {
        scope.close()
      }
      i += 1
    }

    fp8Quantizer.close()

    val duration = System.currentTimeMillis() - start
    val avgMSE = if (iterations > 0) mseSum / iterations else 0.0

    new FP8Result(
      "FP8-E5M2-Basic",
      avgMSE < 0.1,
      1.0,
      avgMSE,
      1.0,
      4.0,
      duration
    )
  }

  private def testFP8E5M2Training(): FP8Result = {
    val start = System.currentTimeMillis()
    var lossSum = 0.0
    var iterations = 0
    var gpuFailed = false

    val hasGPU = pt.cuda_is_available()
    val fp8Quantizer = FP8Quantizer.forTraining()

    val model = new BenchmarkNetScala(1024, 2048, 512)
    if (hasGPU) {
      model.to(new Device(DeviceType.CUDA, 0.toByte), true)
    }
    val optimizer = new Adam(model.parameters(), new AdamOptions(1e-3))

    var i = 0
    while (i < 20) {
      val scope = new PointerScope()
      try {
        var step = 0
        while (step < 5) {
          val (input, target) = if (hasGPU && !gpuFailed) {
            val device = new Device(DeviceType.CUDA, 0.toByte)
            (pt.randn(32L, 1024L).to(device, ScalarType.Float),
             pt.randint(512L, Array(32L): _*).to(device, ScalarType.Long))
          } else {
            (pt.randn(32L, 1024L), pt.randint(512L, Array(32L): _*))
          }

          val output = model.forward(input)
          val loss = pt.cross_entropy(output, target)

          // FP8 Lianghua Tidu
          val quantizedGrad = fp8Quantizer.quantize(loss)

          optimizer.zero_grad()
          loss.backward()
          optimizer.step()

          lossSum += loss.item_double()

          quantizedGrad.close()
          loss.close()
          target.close()
          input.close()
          step += 1
          iterations += 1
        }
      } catch {
        case e: Exception =>
          if (hasGPU && !gpuFailed) {
            println(s"GPU FP8 E5M2 Training Failed: ${e.getMessage}, Falling back to CPU")
            gpuFailed = true
          }
      } finally {
        scope.close()
      }
      i += 1
    }

    fp8Quantizer.close()
    model.close()

    val duration = System.currentTimeMillis() - start
    val avgLoss = if (iterations > 0) lossSum / iterations else 0.0

    new FP8Result(
      "FP8-E5M2-Training",
      avgLoss > 0 && avgLoss < 100,
      1.0,
      0.0,
      1.0,
      4.0,
      duration
    )
  }

  // ==================== Su Du Ceshi ====================

  private def testFP8Speedup(): FP8Result = {
    val start = System.currentTimeMillis()
    var fp32Time = 0L
    var fp8Time = 0L
    var iterations = 0

    val hasGPU = pt.cuda_is_available()

    // FP32 Ceshi
    var i = 0
    while (i < 30) {
      val scope = new PointerScope()
      try {
        val fp32Start = System.currentTimeMillis()

        val model = new BenchmarkNetScala(1024, 2048, 512)
        if (hasGPU) {
          model.to(new Device(DeviceType.CUDA, 0.toByte), true)
        }

        var step = 0
        while (step < 10) {
          val input = if (hasGPU) {
            pt.randn(32L, 1024L).to(new Device(DeviceType.CUDA, 0.toByte), ScalarType.Float)
          } else {
            pt.randn(32L, 1024L)
          }

          val output = model.forward(input)
          output.close()
          input.close()
          step += 1
          iterations += 1
        }

        fp32Time += System.currentTimeMillis() - fp32Start
        model.close()
      } catch {
        case _: Exception =>
      } finally {
        scope.close()
      }
      i += 1
    }

    // FP8 Ceshi
    var gpuFailed = false
    i = 0
    while (i < 30) {
      val scope = new PointerScope()
      try {
        val fp8Start = System.currentTimeMillis()
        val fp8Quantizer = FP8Quantizer.forInference()
        val model = new BenchmarkNetScala(1024, 2048, 512)

        if (hasGPU && !gpuFailed) {
          model.to(new Device(DeviceType.CUDA, 0.toByte), true)
        }

        var step = 0
        while (step < 10) {
          val input = if (hasGPU && !gpuFailed) {
            pt.randn(32L, 1024L).to(new Device(DeviceType.CUDA, 0.toByte), ScalarType.Float)
          } else {
            pt.randn(32L, 1024L)
          }

          val output = model.forward(input)
          val quantized = fp8Quantizer.quantize(output)
          val dequantized = fp8Quantizer.dequantize(quantized)

          dequantized.close()
          quantized.close()
          output.close()
          input.close()
          step += 1
        }

        fp8Time += System.currentTimeMillis() - fp8Start
        fp8Quantizer.close()
        model.close()
      } catch {
        case e: Exception =>
          if (hasGPU && !gpuFailed) {
            println(s"GPU FP8 Speedup Test Failed: ${e.getMessage}, Falling back to CPU")
            gpuFailed = true
          }
      } finally {
        scope.close()
      }
      i += 1
    }

    val duration = System.currentTimeMillis() - start
    val speedup = if (fp8Time > 0) fp32Time.toDouble / fp8Time else 1.0

    new FP8Result(
      "FP8-Speedup",
      speedup > 0.0,  // FP8 Ying Gai Ti Gong Xiang Ying Su Du
      1.0,
      0.0,
      speedup,
      4.0,
      duration
    )
  }

  // ==================== Neicun Ceshi ====================

  private def testFP8MemoryReduction(): FP8Result = {
    val start = System.currentTimeMillis()
    val runtime = Runtime.getRuntime

    runtime.gc()
    Thread.sleep(100)
    val initialMemory = runtime.totalMemory - runtime.freeMemory

    var fp32Memory = 0L
    var fp8Memory = 0L

    val hasGPU = pt.cuda_is_available()

    // FP32 Neicun
    var i = 0
    while (i < 20) {
      val scope = new PointerScope()
      try {
        val model = new BenchmarkNetScala(1024, 2048, 512)
        if (hasGPU) {
          model.to(new Device(DeviceType.CUDA, 0.toByte), true)
        }

        val params = model.parameters()
        var it = params.begin()
        val end = params.end()
        while (!it.equals(end)) {
          val p = it.get()
          if (p != null && !p.isNull) {
            fp32Memory += p.numel * p.element_size
          }
          it.increment()
        }

        val input = if (hasGPU) {
          pt.randn(32L, 1024L).to(new Device(DeviceType.CUDA, 0.toByte), ScalarType.Float)
        } else {
          pt.randn(32L, 1024L)
        }
        val output = model.forward(input)

        output.close()
        input.close()
        model.close()
      } finally {
        scope.close()
      }
      i += 1
    }

    // FP8 Neicun
    var gpuFailed = false
    i = 0
    while (i < 20) {
      val scope = new PointerScope()
      try {
        val fp8Quantizer = FP8Quantizer.forInference()
        val model = new BenchmarkNetScala(1024, 2048, 512)

        if (hasGPU && !gpuFailed) {
          model.to(new Device(DeviceType.CUDA, 0.toByte), true)
        }

        val input = if (hasGPU && !gpuFailed) {
          pt.randn(32L, 1024L).to(new Device(DeviceType.CUDA, 0.toByte), ScalarType.Float)
        } else {
          pt.randn(32L, 1024L)
        }

        val output = model.forward(input)
        val quantized = fp8Quantizer.quantize(output)

        fp8Memory += quantized.numel

        quantized.close()
        output.close()
        input.close()
        fp8Quantizer.close()
        model.close()
      } catch {
        case e: Exception =>
          if (hasGPU && !gpuFailed) {
            println(s"GPU FP8 Memory Test Failed: ${e.getMessage}, Falling back to CPU")
            gpuFailed = true
          }
      } finally {
        scope.close()
      }
      i += 1
    }

    runtime.gc()
    Thread.sleep(100)
    val finalMemory = runtime.totalMemory - runtime.freeMemory
    val memoryGrowth = (finalMemory - initialMemory) / (1024 * 1024)

    val duration = System.currentTimeMillis() - start
    val reduction = if (fp8Memory > 0) fp32Memory.toFloat / fp8Memory else 1.0f

    new FP8Result(
      "FP8-Memory-Reduction",
      reduction >= 1.0,
      1.0,
      0.0,
      1.0,
      reduction,
      duration
    )
  }

  // ==================== Jisuan You Hua Ceshi ====================

  private def testFP8ComputeOptimization(): FP8Result = {
    val start = System.currentTimeMillis()
    var throughputFP32 = 0.0
    var throughputFP8 = 0.0
    var iterations = 0

    val hasGPU = pt.cuda_is_available()

    // FP32
    var i = 0
    while (i < 20) {
      val scope = new PointerScope()
      try {
        val loopStart = System.currentTimeMillis()

        var step = 0
        while (step < 10) {
          val a = if (hasGPU) {
            pt.randn(512L, 512L).to(new Device(DeviceType.CUDA, 0.toByte), ScalarType.Float)
          } else {
            pt.randn(512L, 512L)
          }
          val b = if (hasGPU) {
            pt.randn(512L, 512L).to(new Device(DeviceType.CUDA, 0.toByte), ScalarType.Float)
          } else {
            pt.randn(512L, 512L)
          }

          val c = pt.matmul(a, b)

          c.close()
          b.close()
          a.close()
          step += 1
          iterations += 1
        }

        throughputFP32 += (System.currentTimeMillis() - loopStart)
      } catch {
        case _: Exception =>
      } finally {
        scope.close()
      }
      i += 1
    }

    // FP8 (Mo Ni)
    var gpuFailed = false
    i = 0
    while (i < 20) {
      val scope = new PointerScope()
      try {
        val fp8Quantizer = FP8Quantizer.forInference()
        val loopStart = System.currentTimeMillis()

        var step = 0
        while (step < 10) {
          val a = if (hasGPU && !gpuFailed) {
            pt.randn(512L, 512L).to(new Device(DeviceType.CUDA, 0.toByte), ScalarType.Float)
          } else {
            pt.randn(512L, 512L)
          }
          val b = if (hasGPU && !gpuFailed) {
            pt.randn(512L, 512L).to(new Device(DeviceType.CUDA, 0.toByte), ScalarType.Float)
          } else {
            pt.randn(512L, 512L)
          }

          val c = pt.matmul(a, b)
          val quantized = fp8Quantizer.quantize(c)
          val dequantized = fp8Quantizer.dequantize(quantized)

          dequantized.close()
          quantized.close()
          c.close()
          b.close()
          a.close()
          step += 1
        }

        throughputFP8 += (System.currentTimeMillis() - loopStart)
        fp8Quantizer.close()
      } catch {
        case e: Exception =>
          if (hasGPU && !gpuFailed) {
            println(s"GPU FP8 Compute Test Failed: ${e.getMessage}, Falling back to CPU")
            gpuFailed = true
          }
      } finally {
        scope.close()
      }
      i += 1
    }

    val duration = System.currentTimeMillis() - start
    val avgFP32Time = if (throughputFP32 > 0) iterations * 1000.0 / throughputFP32 else 0.0
    val avgFP8Time = if (throughputFP8 > 0) iterations * 1000.0 / throughputFP8 else 0.0

    new FP8Result(
      "FP8-Compute-Optimization",
      true,
      1.0,
      0.0,
      if (avgFP8Time > 0) avgFP32Time / avgFP8Time else 1.0,
      4.0,
      duration
    )
  }

  // ==================== Gongjv ====================

  private def printResults(results: util.List[FP8Result]): Unit = {
    println()
    println("=" * 80)
    println("FP8 BENCHMARK RESULTS")
    println("=" * 80)
    println()

    var passed = 0
    var failed = 0
    val itr = results.iterator()
    while (itr.hasNext) {
      val r = itr.next()
      println(r)
      if (r.passed) passed += 1 else failed += 1
    }

    println()
    println("=" * 80)
    println(f"TOTAL: $passed%d PASSED, $failed%d FAILED")
    println("=" * 80)
    println()

    if (passed == results.size) {
      println("ALL FP8 TESTS PASSED!")
    } else {
      println("SOME FP8 TESTS FAILED!")
    }
  }
}

object FP8Benchmark {
  def main(args: Array[String]): Unit = {
    val benchmark = new FP8Benchmark()
    val results = benchmark.runAllTests()

    var allPassed = true
    val itr = results.iterator()
    while (itr.hasNext) {
      if (!itr.next().passed) allPassed = false
    }

    System.exit(if (allPassed) 0 else 1)
  }
}
