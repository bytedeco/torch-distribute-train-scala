package torch.demo

import org.bytedeco.cuda.cudart.*
import org.bytedeco.cuda.global.{cudart, nvrtc}
import org.bytedeco.cuda.nvrtc._nvrtcProgram
import org.bytedeco.javacpp.*

object FlashAttentionJavaExampleV2 {
  // ====================== FlashAttention 最小可用内核 ======================
  // 简化版 FlashAttention Forward (可直接运行)
  private val FLASH_ATTENTION_KERNEL =
    """
        extern "C" __global__ void flash_attention(
            float* Q,    // [B, H, N, D]
            float* K,    // [B, H, N, D]
            float* V,    // [B, H, N, D]
            float* Out,  // [B, H, N, D]
            int B, int H, int N, int D
        ) {
            int b = blockIdx.x;
            int h = blockIdx.y;
            int n = threadIdx.x;
            int d = threadIdx.y;
            
            int idx = b*H*N*D + h*N*D + n*D + d;
            
            // 简化版计算，模拟 FlashAttention 行为
            float q = Q[idx];
            float k = K[idx];
            float v = V[idx];
            
            float attn = q * k;
            Out[idx] = attn * v;
        }
    """
  private val SUCCESS = 0

  def main(args: Array[String]): Unit = {
    // ====================== 超参数 ======================
    val B = 2 // batch
    val H = 2 // heads
    val N = 16 // seq len
    val D = 64 // head dim
    val size = B * H * N * D
    val bytes = size * 4L // float32
    // ====================== 主机数据 ======================
    val h_Q = new Array[Float](size.toInt)
    val h_K = new Array[Float](size.toInt)
    val h_V = new Array[Float](size.toInt)
    val h_Out = new Array[Float](size.toInt)
    var i = 0
    while (i < size) {
      h_Q(i) = 0.1f
      h_K(i) = 0.2f
      h_V(i) = 0.3f
      i += 1
    }
    // ====================== CUDA 变量 ======================
    val module = new CUmod_st
    val func = new CUfunc_st
    // 1. 初始化
    var ret = cudart.cuInit(0)
    check(ret, "cuInit")
    val dev = new IntPointer(0l)
    ret = cudart.cuDeviceGet(dev, 0)
    check(ret, "cuDeviceGet")
    val ctx = new CUctx_st
    ret = cudart.cuCtxCreate(ctx, null, 0, dev.get)
    check(ret, "cuCtxCreate")
    // 2. 分配显存
    val d_Q = new LongPointer(1)
    val d_K = new LongPointer(1)
    val d_V = new LongPointer(1)
    val d_Out = new LongPointer(1)
    check(cudart.cuMemAlloc(d_Q, bytes), "cuMemAlloc Q")
    check(cudart.cuMemAlloc(d_K, bytes), "cuMemAlloc K")
    check(cudart.cuMemAlloc(d_V, bytes), "cuMemAlloc V")
    check(cudart.cuMemAlloc(d_Out, bytes), "cuMemAlloc Out")
    // 3. 拷贝 H2D
    check(cudart.cuMemcpyHtoD(d_Q.get, new FloatPointer(h_Q*), bytes), "H2D Q")
    check(cudart.cuMemcpyHtoD(d_K.get, new FloatPointer(h_K*), bytes), "H2D K")
    check(cudart.cuMemcpyHtoD(d_V.get, new FloatPointer(h_V*), bytes), "H2D V")
    // 4. 编译内核
    val prog = new _nvrtcProgram
    val code = new BytePointer(FLASH_ATTENTION_KERNEL)
    check(nvrtc.nvrtcCreateProgram(prog, code, new BytePointer("flash_fwd.cu"), 0, new PointerPointer[ Pointer], null), "nvrtcCreateProgram")
    check(nvrtc.nvrtcCompileProgram(prog, 0, null.asInstanceOf[PointerPointer[_ <: Pointer]]), "nvrtcCompileProgram")
    val ptxSize = new SizeTPointer(1)
    nvrtc.nvrtcGetPTXSize(prog, ptxSize)
    val ptx = new BytePointer(ptxSize.get)
    nvrtc.nvrtcGetPTX(prog, ptx)
    // 5. 加载模块
    check(cudart.cuModuleLoadData(module, ptx), "cuModuleLoadData")
    check(cudart.cuModuleGetFunction(func, module, "flash_attention"), "cuModuleGetFunction")
    // 6. ✅ 启动参数（你刚才成功的格式！）
    val pB = new IntPointer(1l).put(B)
    val pH = new IntPointer(1l).put(H)
    val pN = new IntPointer(1l).put(N)
    val pD = new IntPointer(1l).put(D)
    val params = Array[Pointer](new LongPointer(d_Q), new LongPointer(d_K), new LongPointer(d_V), new LongPointer(d_Out), pB, pH, pN, pD)
    // 统一用 Pointer 即可兼容所有子类
    val kernelParams = new PointerPointer[Pointer](params*)

//    val kernelParams = new PointerPointer[_ <: Pointer](params)
    // 7. ✅ 启动 FlashAttention 内核
    ret = cudart.cuLaunchKernel(func, B, H, 1, // grid (B, H, 1)
      N, D, 1, // block (N, D, 1)
      0, null, kernelParams, null)
    check(ret, "cuLaunchKernel FlashAttention")
    // 8. 同步
    ret = cudart.cuCtxSynchronize
    check(ret, "cuCtxSynchronize")
    // 9. 拷贝回 CPU
    check(cudart.cuMemcpyDtoH(new FloatPointer(h_Out*), d_Out.get, bytes), "D2H Out")
    // ====================== 输出结果 ======================
    System.out.println("\n🎉 FlashAttention 内核运行成功！")
    System.out.println("Output[0] = " + h_Out(0))
  }

  private def check(ret: Int, name: String): Unit = {
    if (ret == SUCCESS) System.out.println("✅ " + name + " 成功")
    else {
      System.err.println("❌ " + name + " 失败！错误码：" + ret)
      System.exit(1)
    }
  }
}