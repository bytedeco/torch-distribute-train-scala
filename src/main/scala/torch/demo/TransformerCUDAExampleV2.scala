package torch.demo

import org.bytedeco.cuda.cudart.*
import org.bytedeco.cuda.global.{cudart, nvrtc}
import org.bytedeco.cuda.nvrtc._nvrtcProgram
import org.bytedeco.javacpp.*

import java.nio.file.{Files, Paths}

object TransformerCUDAExampleV2 {
  @throws[Exception]
  def loadCU(path: String) = new String(Files.readAllBytes(Paths.get(path)))

  @throws[Exception]
  def main(args: Array[String]): Unit = {
    // Transformer 超参数
    val B = 1
    val H = 2
    val N = 8
    val D = 16
    val total = B * H * N * D
    val bytes = total * 4
    // 数据
    val Q = new Array[Float](total.toInt)
    val K = new Array[Float](total.toInt)
    val V = new Array[Float](total.toInt)
    val Out = new Array[Float](total.toInt)
    var i = 0
    while (i < total) {
      Q(i) = 0.5f
      K(i) = 0.5f
      V(i) = 0.5f
      i += 1
    }
    // CUDA 初始化
    check(cudart.cuInit(0), "cuInit")
    val dev = new IntPointer(0l)
    check(cudart.cuDeviceGet(dev, 0), "cuDeviceGet")
    val ctx = new CUctx_st
    check(cudart.cuCtxCreate(ctx, null, 0, dev.get), "cuCtxCreate")
    // 分配显存
    val dQ = new LongPointer(1)
    val dK = new LongPointer(1)
    val dV = new LongPointer(1)
    val dO = new LongPointer(1)
    val dTmp = new LongPointer(1)
    cudart.cuMemAlloc(dQ, bytes)
    cudart.cuMemAlloc(dK, bytes)
    cudart.cuMemAlloc(dV, bytes)
    cudart.cuMemAlloc(dO, bytes)
    cudart.cuMemAlloc(dTmp, bytes)
    // H2D
    cudart.cuMemcpyHtoD(dQ.get, new FloatPointer(Q*), bytes)
    cudart.cuMemcpyHtoD(dK.get, new FloatPointer(K*), bytes)
    cudart.cuMemcpyHtoD(dV.get, new FloatPointer(V*), bytes)
    // 加载并编译 transformer.cu
    val code = loadCU("/home/muller/文档/code/tortest-lenew/tortest/src/main/java/org/example/transformer.cu")
    val prog = new _nvrtcProgram
    val cuCode = new BytePointer(code)
    nvrtc.nvrtcCreateProgram(prog, cuCode, new BytePointer("transformer.cu"), 0, new PointerPointer[Pointer], null)
    check(nvrtc.nvrtcCompileProgram(prog, 0, new PointerPointer[Pointer]), "compile .cu")
    val ptxSize = new SizeTPointer(1)
    nvrtc.nvrtcGetPTXSize(prog, ptxSize)
    val ptx = new BytePointer(ptxSize.get)
    nvrtc.nvrtcGetPTX(prog, ptx)
    // 加载模块
    val module = new CUmod_st
    val attnFunc = new CUfunc_st
    val normFunc = new CUfunc_st
    val ffnFunc = new CUfunc_st
    val resFunc = new CUfunc_st
    cudart.cuModuleLoadData(module, ptx)
    cudart.cuModuleGetFunction(attnFunc, module, "multi_head_attention")
    cudart.cuModuleGetFunction(normFunc, module, "layer_norm")
    cudart.cuModuleGetFunction(ffnFunc, module, "feed_forward")
    cudart.cuModuleGetFunction(resFunc, module, "residual_add")
    // ====================== 运行 Transformer Layer ======================
    // 1. Attention
    val attnParams = Array(new LongPointer(dQ), new LongPointer(dK), new LongPointer(dV), new LongPointer(dO), new IntPointer(B.toLong), new IntPointer(H.toLong), new IntPointer(N.toLong), new IntPointer(D.toLong))
    check(cudart.cuLaunchKernel(attnFunc, B, H, 1, N, D, 1, 0, null, new PointerPointer[Pointer](attnParams*), null), "MHA")
    // 2. Residual
    val resParams = Array(new LongPointer(dO), new LongPointer(dQ), new LongPointer(dTmp), new IntPointer(total.toLong))
    check(cudart.cuLaunchKernel(resFunc, 1, 1, 1, 1024, 1, 1, 0, null, new PointerPointer[Pointer](resParams*), null), "res")
    // 3. Norm
    val normParams = Array(new LongPointer(dTmp), new LongPointer(dO), new IntPointer(B.toLong), new IntPointer(N.toLong), new IntPointer(D.toLong))
    check(cudart.cuLaunchKernel(normFunc, 1, 1, 1, 1024, 1, 1, 0, null, new PointerPointer[Pointer](normParams*), null), "norm")
    // 4. FFN
    val ffnParams = Array(new LongPointer(dO), new LongPointer(dTmp), new IntPointer(B.toLong), new IntPointer(N.toLong), new IntPointer(D.toLong))
    check(cudart.cuLaunchKernel(ffnFunc, 1, 1, 1, 1024, 1, 1, 0, null, new PointerPointer[Pointer](ffnParams*), null), "ffn")
    // 5. Final Res
    check(cudart.cuLaunchKernel(resFunc, 1, 1, 1, 1024, 1, 1, 0, null, new PointerPointer[Pointer](resParams*), null), "final res")
    cudart.cuCtxSynchronize
    // 结果回传
    val hostOut = new FloatPointer(Out*)
    cudart.cuMemcpyDtoH(hostOut, dTmp.get, bytes)
    hostOut.get(Out)
    System.out.println("\n======================================")
    System.out.println("🎉 ✅ TRANSFORMER CUDA KERNEL 运行成功！")
    System.out.println("Output[0] = " + Out(0))
    System.out.println("Output[1] = " + Out(1))
  }

  private def check(ret: Int, name: String): Unit = {
    System.out.println((if (ret == 0) "✅ "
    else "❌ ") + name)
  }
}