package torch.benchmark

import org.bytedeco.pytorch._
import org.bytedeco.pytorch.global.torch
import org.bytedeco.pytorch.SequentialImpl
import org.bytedeco.pytorch.Module


/**
 * BenchmarkNet - Simple MLP for benchmarking. Must be in torch package for javacpp compatibility.
 */
class BenchmarkNet(inputSize: Long, hiddenSize: Long, outputSize: Long) extends Module {
  final private var layers: SequentialImpl = null
  layers = register_module("layers", new SequentialImpl)
  layers.push_back(new LinearImpl(inputSize, hiddenSize))
  layers.push_back(new ReLUImpl)
  layers.push_back(new LinearImpl(hiddenSize, hiddenSize))
  layers.push_back(new ReLUImpl)
  layers.push_back(new LinearImpl(hiddenSize, outputSize))


  def forward(x: Tensor): Tensor = layers.forward(x)
}