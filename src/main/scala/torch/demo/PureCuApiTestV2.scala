package torch.demo

import org.bytedeco.cuda.cudart.{CUctxCreateParams, CUctx_st}
import org.bytedeco.cuda.global.cudart
import org.bytedeco.javacpp.{FloatPointer, IntPointer, LongPointer}

object PureCuApiTestV2 {
  def main(args: Array[String]): Unit = {
    // ==================== 1. 初始化
    cudart.cuInit(0)
    // ==================== 2. 获取设备
    val devID = new IntPointer(1l)
    cudart.cuDeviceGet(devID, 0)
    // ==================== 3. 按照你API创建上下文（4参数！）
    val ctx = new CUctx_st
    val params = new CUctxCreateParams // 必须创建对象，不能传null

    // 🔥 你的API：cuCtxCreate(CUctx_st, CUctxCreateParams, flags, dev)
    cudart.cuCtxCreate(ctx, params, 0, devID.get)
    // ==================== 4. 分配显存
    val size = 4 * 4
    val devPtr = new LongPointer(1)
    cudart.cuMemAlloc(devPtr, size)
    // ==================== 5. 你要的 API：主机 → 显卡
    val data = Array(123f, 123f, 123f, 123f)
    val hostPtr = new FloatPointer(data*)
    cudart.cuMemcpyHtoD(devPtr.get, hostPtr, size)
    // ==================== 6. 你要的 API：显卡 → 主机
    val result = new Array[Float](4)
    val resPtr = new FloatPointer(result*)
    cudart.cuMemcpyDtoH(resPtr, devPtr.get, size)
    resPtr.get(result)
    // ==================== 输出
    System.out.println("GPU 地址：" + devPtr.get)
    System.out.println("结果：")
    for (v <- result) {
      System.out.print(v + " ")
    }
  }
}