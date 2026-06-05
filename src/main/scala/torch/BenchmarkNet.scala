package torch

import org.bytedeco.pytorch._
import org.bytedeco.pytorch.global.torch as pt
import org.bytedeco.pytorch.SequentialImpl

/** BenchmarkNetScala - Simple MLP for benchmarking. Extends Module for JavaCPP compatibility. */
class BenchmarkNetScala(
    val inputSize: Long,
    val hiddenSize: Long,
    val outputSize: Long
) extends Module {
  private val layers = register_module("layers", new SequentialImpl())

  layers.push_back(new LinearImpl(inputSize, hiddenSize))
  layers.push_back(new ReLUImpl())
  layers.push_back(new LinearImpl(hiddenSize, hiddenSize))
  layers.push_back(new ReLUImpl())
  layers.push_back(new LinearImpl(hiddenSize, outputSize))

  def forward(x: Tensor): Tensor = layers.forward(x)

  override def toString(): String = s"BenchmarkNet($inputSize->$hiddenSize->$outputSize)"
}