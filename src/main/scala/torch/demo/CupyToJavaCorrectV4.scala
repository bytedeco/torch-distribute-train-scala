package torch.demo

import org.bytedeco.cuda.cudart.*
import org.bytedeco.cuda.global.{cudart, nvrtc}
import org.bytedeco.cuda.nvrtc._nvrtcProgram
import org.bytedeco.javacpp.*

object CupyToJavaCorrectV4 {
  private val KERNEL =
    """
        extern "C" __global__ void matrixMul(float* A, float* B, float* C, int N) {
            int row = blockIdx.y;
            int col = blockIdx.x;
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[row * N + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
        """
  private val SUCCESS = 0

  def main(args: Array[String]): Unit = {
    val N = 2
    val bytes = N * N * 4L
    val hA = Array(1.0f, 2.0f, 3.0f, 4.0f)
    val hB = Array(5.0f, 6.0f, 7.0f, 8.0f)
    val hC = new Array[Float](4)
    val module = new CUmod_st
    val func = new CUfunc_st
    // ========== CUDA 初始化（你指定的正确API）==========
    var ret = cudart.cuInit(0)
    check(ret, "cuInit")
    val dev = new IntPointer(0l)
    ret = cudart.cuDeviceGet(dev, 0)
    check(ret, "cuDeviceGet")
    val ctx = new CUctx_st
    ret = cudart.cuCtxCreate(ctx, null, 0, dev.get)
    check(ret, "cuCtxCreate")
    // ========== 分配显存 ==========
    val dA = new LongPointer(1)
    val dB = new LongPointer(1)
    val dC = new LongPointer(1)
    check(cudart.cuMemAlloc(dA, bytes), "cuMemAlloc dA")
    check(cudart.cuMemAlloc(dB, bytes), "cuMemAlloc dB")
    check(cudart.cuMemAlloc(dC, bytes), "cuMemAlloc dC")
    // ========== 拷贝数据到GPU ==========
    val fpA = new FloatPointer(hA*)
    val fpB = new FloatPointer(hB*)
    check(cudart.cuMemcpyHtoD(dA.get, fpA, bytes), "cuMemcpyHtoD A")
    check(cudart.cuMemcpyHtoD(dB.get, fpB, bytes), "cuMemcpyHtoD B")
    // ========== NVRTC 编译内核 ==========
    val prog = new _nvrtcProgram
    val code = new BytePointer(KERNEL)
    check(nvrtc.nvrtcCreateProgram(prog, code, new BytePointer("kernel.cu"), 0, new PointerPointer[Pointer], null), "nvrtcCreateProgram")
    check(nvrtc.nvrtcCompileProgram(prog, 0, null.asInstanceOf[PointerPointer[_ <: Pointer]]), "nvrtcCompileProgram")
    val ptxSize = new SizeTPointer(1)
    check(nvrtc.nvrtcGetPTXSize(prog, ptxSize), "nvrtcGetPTXSize")
    val ptx = new BytePointer(ptxSize.get)
    check(nvrtc.nvrtcGetPTX(prog, ptx), "nvrtcGetPTX")
    // ========== 加载模块 ==========
    check(cudart.cuModuleLoadData(module, ptx), "🔥 cuModuleLoadData")
    check(cudart.cuModuleGetFunction(func, module, "matrixMul"), "🔥 cuModuleGetFunction")
    // ########################################################################
    // ✅✅✅【终极正确：修复编译错误 + 700错误】
    // CUDA 内核要求：参数是 「指针的指针」
    // ########################################################################
    val params = Array[Pointer](new LongPointer(dA), // 设备指针地址
      new LongPointer(dB), new LongPointer(dC), new IntPointer(1l).put(N))
    //        Pointer[] params = new Pointer[]{
    //                new LongPointer(dA.get()),  // ✅ 传地址！
    //                new LongPointer(dB.get()),
    //                new LongPointer(dC.get()),
    //                new IntPointer(N)
    //        };
    val kernelParams = new PointerPointer[Pointer](params*)
    //        PointerPointer kernelParams = new PointerPointer(params);
    // ========== 启动内核（和Python完全一致）==========
    ret = cudart.cuLaunchKernel(func, N, N, 1, // grid (2,2,1)
      1, 1, 1, // block (1,1,1)
      0, null, kernelParams, null)
    check(ret, "🔥 cuLaunchKernel")
    // ========== 同步 ==========
    ret = cudart.cuCtxSynchronize
    check(ret, "cuCtxSynchronize")
    // ========== 拷贝回CPU ==========
    val fpC = new FloatPointer(hC*)
    check(cudart.cuMemcpyDtoH(fpC, dC.get, bytes), "cuMemcpyDtoH C")
    fpC.get(hC)
    // ========== 最终结果 ==========
    System.out.println("\n🎉 【完全成功】结果：")
    for (v <- hC) {
      System.out.print(v + " ")
    }
  }

  // 统一校验
  private def check(ret: Int, name: String): Unit = {
    if (ret == SUCCESS) System.out.println("✅ " + name + " 成功")
    else {
      System.err.println("❌ " + name + " 失败！错误码：" + ret)
      System.exit(1)
    }
  }
}