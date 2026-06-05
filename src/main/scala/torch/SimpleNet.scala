package torch

//package torch
//
//import org.bytedeco.pytorch._
//import org.bytedeco.pytorch.global.torch as pt
//import org.bytedeco.pytorch.Module
//
///** SimpleNet - Jandan feedforward shejui Wexngluo mogmo */
//class SimpleNet(
//    val inputSize: Long,
//    val hiddenSize: Long,
//    val numClasses: Long
//) extends Module {
//  private val fc1 = register_module("fc1", new LinearImpl(inputSize, hiddenSize))
//  private val fc2 = register_module("fc2", new LinearImpl(hiddenSize, hiddenSize))
//  private val fc3 = register_module("fc3", new LinearImpl(hiddenSize, numClasses))
//
//  def forward(x: Tensor): Tensor = {
//    var out = fc1.forward(x).relu()
//    out = fc2.forward(out).relu()
//    out = fc3.forward(out)
//    out.log_softmax(1)
//  }
//
//  override def toString(): String = s"SimpleNet(input=$inputSize, hidden=$hiddenSize, classes=$numClasses)"
//}