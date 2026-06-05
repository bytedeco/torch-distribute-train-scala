package torch.benchmark

/** QuantizationMain - Lianghua Kuangjia Zonghe Ceshi Yan Shi
 * Tong Yi Yunxing:
 * - QuantizationBenchmark - Zonghe Lianghua Ceshi
 * - FP8Benchmark - FP8 Lianghua Ceshi
 */
object QuantizationMain {

  def printBanner(): Unit = {
    println("╔════════════════════════════════════════════════════════════════════════════════╗")
    println("║                                                                              ║")
    println("║            JavaCPP-PyTorch Quantization Framework - Complete Suite           ║")
    println("║                                                                              ║")
    println("║  Zhi Chi Lianghua Moshi:                                                     ║")
    println("║    1. FP8 E4M3FN - Jingsuan Zhi Chi (Inference)                          ║")
    println("║    2. FP8 E5M2 - Shuang Biaoshi (Training)                              ║")
    println("║    3. INT8 - Zheng Shu Ba Wei                                             ║")
    println("║    4. INT4 - Zheng Shu Si Wei                                              ║")
    println("║    5. BF16 - Brain Float 16                                               ║")
    println("║    6. FP16 - Fu Dian Shi Liu                                               ║")
    println("║                                                                              ║")
    println("║  Ceshi Fan Wei:                                                              ║")
    println("║    - Wen Ding Xing: Neicun, Shuzhi, Lianghua Guo Cheng                    ║")
    println("║    - Jian Zhu Xing: Duo Zhong Moshi, Duo Zhong Canshu                     ║")
    println("║    - Xiao Lv Xing: Jisuan Su Du, Cunchu Shi Yong                          ║")
    println("║    - Jing Du: FP32 vs Lianghua Jing Du Dui Bi                            ║")
    println("║                                                                              ║")
    println("╚════════════════════════════════════════════════════════════════════════════════╝")
    println()
  }

  def main(args: Array[String]): Unit = {
    printBanner()

    var runQuantization = true
    var runFP8 = true
    var iterations = 50
    var batchSize = 32

    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--quantization-only" | "-q" =>
          runFP8 = false
        case "--fp8-only" | "-f" =>
          runQuantization = false
        case "--iterations" | "-i" =>
          i += 1
          iterations = args(i).toInt
        case "--batch-size" | "-b" =>
          i += 1
          batchSize = args(i).toInt
        case "--help" | "-h" =>
          println("Usage: QuantizationMain [options]")
          println("  --quantization-only, -q   Run only quantization benchmarks")
          println("  --fp8-only, -f           Run only FP8 benchmarks")
          println("  --iterations, -i N      Set number of iterations (default: 50)")
          println("  --batch-size, -b N       Set batch size (default: 32)")
          println("  --help, -h               Show this help")
          return
        case _ =>
      }
      i += 1
    }

    println(s"Pei Zhi: iterations=$iterations, batchSize=$batchSize")
    println()

    val startTime = System.currentTimeMillis()
    var totalPassed = 0
    var totalFailed = 0

    // ========== Lianghua Zonghe Ceshi ==========
    if (runQuantization) {
      println("=" * 80)
      println("BUZHOU 1: LIANGHUA ZONGHE CESHI")
      println("=" * 80)
      println()

      val quantBenchmark = new QuantizationBenchmark()
      val quantResults = quantBenchmark.runAllTests(iterations)

      val itr = quantResults.iterator()
      while (itr.hasNext) {
        val r = itr.next()
        if (r.passed) totalPassed += 1 else totalFailed += 1
      }
    }

    // ========== FP8 Ceshi ==========
    if (runFP8) {
      println()
      println("=" * 80)
      println("BUZHOU 2: FP8 LIANGHUA CESHI")
      println("=" * 80)
      println()

      val fp8Benchmark = new FP8Benchmark()
      val fp8Results = fp8Benchmark.runAllTests()

      val itr = fp8Results.iterator()
      while (itr.hasNext) {
        val r = itr.next()
        if (r.passed) totalPassed += 1 else totalFailed += 1
      }
    }

    // ========== Zong Jie ==========
    val endTime = System.currentTimeMillis()
    val totalDuration = endTime - startTime

    println()
    println("=" * 80)
    println("ZONG HE ZONG JIE")
    println("=" * 80)
    println()
    println(f"Zong Ceshi Shu: ${totalPassed + totalFailed}%d")
    println(f"Tong Guo Shu:    $totalPassed%d")
    println(f"Shi Bai Shu:    $totalFailed%d")
    println(f"Zong Shi Chang: ${totalDuration / 1000.0}%.1f miao")
    println()

    if (totalFailed == 0) {
      println("ALL QUANTIZATION TESTS PASSED!")
      println()
      println("Kuangjia Te Dian:")
      println("  - Zhi Chi FP8 E4M3FN / E5M2 Lianghua")
      println("  - Zhi Chi INT8 / INT4 Lianghua")
      println("  - Zhi Chi Dongtai / Jingtai / Quan Zhong Lianghua")
      println("  - Zhi Chi Jiaoyan He Calibrator")
      println("  - Wan Mei Shi Pei PyTorch Python API")
      System.exit(0)
    } else {
      println("SOME QUANTIZATION TESTS FAILED!")
      println("Qing Jian Cha Shangshu Jie Guo Bing Xiu Fu Wen Ti.")
      System.exit(1)
    }
  }
}
