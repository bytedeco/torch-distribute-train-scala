package torch.benchmark

import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch.*
import org.bytedeco.pytorch.global.torch as pt
import org.bytedeco.pytorch.global.torch.ScalarType
import org.bytedeco.pytorch.global.torch.DeviceType
import torch.benchmark.DDPEfficiencyBenchmark2.EfficiencyResult
//import torch.{BenchmarkNet, SimpleNet}
import torch.amp.{AutoCast, GradScaler}
//import torch.benchmark.DDPEfficiencyBenchmark.EfficiencyResult

import java.util

/** DDPEfficiencyBenchmark - Ce Shi DDP Xunlian de Jisuan Xiaolv he Tuliu Liang */
class DDPEfficiencyBenchmark2 {

  def benchmarkThroughput(
    name: String,
    batchSize: Int,
    steps: Int,
    bf16: Boolean,
    fp16: Boolean
  ): EfficiencyResult = {
    val start = System.currentTimeMillis()

    var numParams = 0
    var totalLoss = 0.0

    var step = 0
    while (step < steps) {
      val scope = new PointerScope()
      try {
        val model = new BenchmarkNet(512, 256, 10)
        val params = model.parameters()

        val optimizer = new Adam(params, new AdamOptions(1e-3))
        val scaler = if (bf16 || fp16) new GradScaler() else null

        if (bf16) {
          val ac = AutoCast.cpu(AutoCast.Precision.BF16)
          try {
            val input = pt.randn(Array(batchSize, 512l)*)
            val target = pt.randint(10l, Array(batchSize.toLong)*)
            val output = model.forward(input)
            var loss = pt.cross_entropy(output, target)
            if (scaler != null) loss = scaler.scale(loss)
            loss.backward()
            if (scaler != null) scaler.step(optimizer, params)
            else optimizer.step()
            if (scaler != null) scaler.update()
            totalLoss += loss.item_double()
            loss.close()
          } finally {
            ac.close()
          }
        } else if (fp16) {
          val ac = AutoCast.cpu(AutoCast.Precision.FP16)
          try {
            val input = pt.randn(Array(batchSize, 512l)*)
            val target = pt.randint(10, Array(batchSize.toLong)*)
            val output = model.forward(input)
            var loss = pt.cross_entropy(output, target)
            if (scaler != null) loss = scaler.scale(loss)
            loss.backward()
            if (scaler != null) scaler.step(optimizer, params)
            else optimizer.step()
            if (scaler != null) scaler.update()
            totalLoss += loss.item_double()
            loss.close()
          } finally {
            ac.close()
          }
        } else {
          val input = pt.randn(Array(batchSize, 512l)*)
          val target = pt.randint(10l, Array(batchSize.toLong)*)
          val output = model.forward(input)
          val loss = pt.cross_entropy(output, target)
          optimizer.zero_grad()
          loss.backward()
          optimizer.step()
          totalLoss += loss.item_double()
          loss.close()
        }

        numParams = params.size.toInt
      } finally {
        scope.close()
      }
      step += 1
    }

    val duration = System.currentTimeMillis() - start
    val throughput = (steps * batchSize) * 1000.0 / duration
    val avgStepTime = duration / steps.toDouble
    val memoryMB = numParams * 4.0 / (1024.0 * 1024.0) * 3

    new EfficiencyResult(name, throughput, avgStepTime, memoryMB, duration)
  }

  def benchmarkMultiLayerStack(name: String, depth: Int, steps: Int): EfficiencyResult = {
    val start = System.currentTimeMillis()

    var step = 0
    while (step < steps) {
      val scope = new PointerScope()
      try {
        var input = pt.randn(Array(16l, 256l)*)
        var i = 0
        while (i < depth) {
          val w = pt.randn(Array(256l, 256l)*)
          input = pt.relu(pt.addmm(pt.zeros(Array(16l, 256l)*), input, w))
          i += 1
        }
      } finally {
        scope.close()
      }
      step += 1
    }

    val duration = System.currentTimeMillis() - start
    val throughput = (steps * 16) * 1000.0 / duration

    new EfficiencyResult(name, throughput, duration / steps.toDouble, 0, duration)
  }

  def run(): util.List[EfficiencyResult] = {
    val results = new util.ArrayList[EfficiencyResult]()

    println("FP32 Jichu")
    results.add(benchmarkThroughput("FP32 Baseline", 32, 2, false, false))

    println("BF16 Hunhe Jingdu")
    results.add(benchmarkThroughput("BF16 Mixed Precision", 32, 2, true, false))

    println("FP16 Hunhe Jingdu")
    results.add(benchmarkThroughput("FP16 Mixed Precision", 32, 5, false, true))

    println("Da Pi Ci BF16")
    results.add(benchmarkThroughput("Large Batch BF16", 64, 2, true, false))

    println("GradScaler Ka Zai")
    results.add(benchmarkThroughput("GradScaler Overhead", 32, 2, true, true))

    println("Duo Ceng Stack")
    results.add(benchmarkMultiLayerStack("Multi-Layer Stack", 16, 100))

    println()
    println("=" * 70)
    println("Efficiency Benchmark Results")
    println("=" * 70)

    val itr = results.iterator()
    while (itr.hasNext) {
      println(itr.next().toString)
    }

    println()
    var fastest: EfficiencyResult = null
    val resultsItr = results.iterator()
    while (resultsItr.hasNext) {
      val r = resultsItr.next()
      if (fastest == null || r.throughput > fastest.throughput) {
        fastest = r
      }
    }
    if (fastest != null) {
      println(f"Best throughput: ${fastest.name} at ${fastest.throughput}%.2f samples/s")
    }
    println("Efficiency Benchmark Completed!")

    results
  }
}

object DDPEfficiencyBenchmark2 {
  class EfficiencyResult(
    val name: String,
    val throughput: Double,
    val avgStepTime: Double,
    val memoryUsed: Double,
    val durationMs: Long
  ) {
    override def toString: String =
      f"  ${"%-30s".format(name)}throughput=${throughput}%.2f samples/s, stepTime=${avgStepTime}%.2f ms, memory=${memoryUsed}%.1f MB, time=${durationMs}%d ms"
  }

  def main(args: Array[String]): Unit = {
    println("╔══════════════════════════════════════════════════════╗")
    println("║       DDP Efficiency Benchmark                            ║")
    println("╚══════════════════════════════════════════════════════╝")
    println()

    val benchmark = new DDPEfficiencyBenchmark2()
    benchmark.run()
  }
}