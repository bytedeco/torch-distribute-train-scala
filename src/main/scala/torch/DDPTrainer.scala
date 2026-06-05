package torch

//package torch
//
//import org.bytedeco.pytorch._
//import org.bytedeco.pytorch.global.torch as pt
//import org.bytedeco.pytorch.nccl.ProcessGroupNCCL
//
//import java.util
//
///** DDPTrainer - Multiple GPU Xunlian Qi (Gradient tongbu via NCCL) */
//class DDPTrainer(
//    val model: Module,
//    val rank: Int,
//    val worldSize: Int,
//    masterAddr: String
//) {
//  private val fileStore = new FileStore(masterAddr, worldSize)
//  private val pgOptions = ProcessGroupNCCL.Options.create(true)
//  private val processGroup = new ProcessGroupNCCL(fileStore, rank, worldSize, pgOptions)
//
//  broadcastParameters()
//
//  println(s"[Rank $rank] DDP Trainer initialized")
//
//  /** Guangbo Can Shu */
//  private def broadcastParameters(): Unit = {
//    val params = util.Collections.singletonList(model.parameters().get(0).data)
//    val opts = new BroadcastOptions()
//    opts.rootRank(0)
//    val tensorVec = new TensorVector(params.toArray(new Array[Tensor](0)))
//    processGroup.broadcast(tensorVec, opts)._wait()
//  }
//
//  /** All-Reduce Tidu */
//  private def allReduceGradients(): Unit = {
//    val paramVector = model.parameters()
//    val begin = paramVector.begin()
//    val end = paramVector.end()
//
//    val gradients = new util.ArrayList[Tensor]()
//    while (!begin.equals(end)) {
//      val param = begin.get()
//      if (param.grad().defined()) {
//        gradients.add(param.grad())
//      }
//      begin.increment()
//    }
//
//    val itr = gradients.iterator()
//    while (itr.hasNext) {
//      val grad = itr.next()
//      val gradClone = grad.clone()
//      val tensorList = util.Collections.singletonList(gradClone)
//      val opts = new AllreduceOptions()
//      opts.reduceOp(new ReduceOp(ReduceOp.RedOpType.SUM))
//      val tensorVec = new TensorVector(tensorList.toArray(new Array[Tensor](0)))
//      processGroup.allreduce(tensorVec, opts)._wait()
//      grad.copy_(gradClone.div_(new Scalar(worldSize)))
//    }
//  }
//
//  /** Xunlian Bu */
//  def trainStep(input: Tensor, target: Tensor, optimizer: Optimizer): Tensor = {
//    val simpleModel = model.asInstanceOf[SimpleNet]
//    val output = simpleModel.forward(input)
//    val loss = pt.cross_entropy(output, target)
//
//    optimizer.zero_grad()
//    loss.backward()
//
//    allReduceGradients()
//
//    optimizer.step()
//    loss
//  }
//
//  /** Xunlian Loop */
//  def train(
//    optimizer: Optimizer,
//    trainData: util.List[Tensor],
//    trainLabels: util.List[Tensor],
//    sampler: DistributedSampler,
//    numEpochs: Int
//  ): Unit = {
//    model.train(true)
//    val batchSize = 32
//
//    var epoch = 0
//    while (epoch < numEpochs) {
//      sampler.setEpoch(epoch)
//      var totalLoss = 0.0
//      var count = 0
//      val indices = sampler.getIndices
//
//      println(s"\n[Rank $rank] Epoch ${epoch + 1}/$numEpochs - Processing ${indices.size} samples")
//
//      var batchStart = 0
//      while (batchStart < indices.size) {
//        val batchEnd = Math.min(batchStart + batchSize, indices.size)
//        val batchIndices = indices.subList(batchStart, batchEnd)
//
//        val batchDataList = new util.ArrayList[Tensor]()
//        val batchLabelList = new util.ArrayList[Tensor]()
//
//        val idxItr = batchIndices.iterator()
//        while (idxItr.hasNext) {
//          val idx = idxItr.next()
//          val dataIdx = (idx % trainData.size).toInt
//          batchDataList.add(trainData.get(dataIdx))
//          batchLabelList.add(trainLabels.get(dataIdx))
//        }
//
//        val batchInpVec = new TensorVector(batchDataList.toArray(new Array[Tensor](0)))
//        val batchTargetVec = new TensorVector(batchLabelList.toArray(new Array[Tensor](0)))
//        val dataBatch = pt.cat(batchInpVec)
//        val labelBatch = pt.cat(batchTargetVec)
//
//        val loss = trainStep(dataBatch, labelBatch, optimizer)
//
//        totalLoss += pt.mean(loss).item_double()
//        count += 1
//        batchStart = batchEnd
//      }
//
//      println(s"[Rank $rank] Epoch Avg Loss: ${totalLoss / count}")
//      epoch += 1
//    }
//  }
//
//  def close(): Unit = {
//    processGroup.shutdown()
//  }
//}