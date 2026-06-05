package torch

//package torch
//
//import java.util
//
///** DistributedSampler - Jupei Shuju Ji Dao Duoge Jin Cheng */
//class DistributedSampler(
//    totalSamples: Long,
//    val rank: Int,
//    val worldSize: Int,
//    shuffle: Boolean = true,
//    seed: Int = 42
//) {
//  private val numSamples: Long = totalSamples
//  private var numSamplesPerRank: Long = (numSamples + worldSize - 1) / worldSize
//  private val indices = new util.ArrayList[Long]()
//  private var currentEpoch: Int = 0
//
//  println(s"[Rank $rank] Sampler initialized: $numSamplesPerRank samples per rank")
//
//  def setEpoch(epoch: Int): Unit = {
//    currentEpoch = epoch
//    indices.clear()
//
//    val allIndices = new util.ArrayList[Long]()
//    var i = 0L
//    while (i < numSamples) {
//      allIndices.add(i)
//      i += 1
//    }
//
//    if (shuffle) {
//      util.Collections.shuffle(allIndices, new java.util.Random(seed + epoch))
//    }
//
//    val totalSize = numSamplesPerRank * worldSize
//    while (allIndices.size < totalSize) {
//      allIndices.add(allIndices.get(allIndices.size % numSamples.toInt))
//    }
//
//    var j = rank.toLong
//    while (j < allIndices.size) {
//      indices.add(allIndices.get(j.toInt))
//      j += worldSize
//    }
//  }
//
//  def getIndices: util.List[Long] = indices
//
//  def size: Long = numSamplesPerRank
//
//  def getEpoch: Int = currentEpoch
//}