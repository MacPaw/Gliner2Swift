// Copyright 2026 MacPaw Way Ltd.
//
//    Licensed under the Apache License, Version 2.0 (the "License");
//    you may not use this file except in compliance with the License.
//    You may obtain a copy of the License at
//
//        http://www.apache.org/licenses/LICENSE-2.0
//
//    Unless required by applicable law or agreed to in writing, software
//    distributed under the License is distributed on an "AS IS" BASIS,
//    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//    See the License for the specific language governing permissions and
//    limitations under the License.
//
// RelationScorer.swift
// GLiNER2.5 sparse relation scoring.
//
// Matches Python: gliner2/models/boundary/relations.py:SparseRelationScorer. The typed
// pair generator that feeds it runs on the host (Decoding/RelationDecoder.swift).

import Foundation
import MLX
import MLXNN

/// One proposed (head span, tail span) pair for a relation type of one sample.
public struct RelationPair: Sendable, Equatable {
    public let relationIndex: Int
    public let headStart: Int
    public let headEnd: Int
    public let tailStart: Int
    public let tailEnd: Int
    public let headProbability: Float
    public let tailProbability: Float
}

/// Scores proposed relation pairs from four endpoint word states, the relation query
/// (head-role ⧺ tail-role marker states), relative order and normalised distance, plus a
/// gated bilinear / linear term over span-mean content.
///
/// Prefix `relationScorer.*`.
public final class SparseRelationScorer: Module {
    public let mlp: TwoLayerMLP
    public let headContentProjection: Linear
    public let tailContentProjection: Linear
    public let relationContentGate: Linear
    public let contentLinear: Linear
    let hiddenSize: Int

    public init(hiddenSize: Int, relationQueryDim: Int) {
        self.hiddenSize = hiddenSize
        self.mlp = TwoLayerMLP(4 * hiddenSize + relationQueryDim + 2, hiddenSize, 1, activation: .gelu)
        self.headContentProjection = Linear(hiddenSize, hiddenSize)
        self.tailContentProjection = Linear(hiddenSize, hiddenSize)
        self.relationContentGate = Linear(relationQueryDim, hiddenSize)
        self.contentLinear = Linear(2 * hiddenSize + relationQueryDim, 1)
        super.init()
    }

    /// Score one sample's pairs.
    ///
    /// - Parameters:
    ///   - wordStates: `[L, H]` the sample's word states, **unpadded**. Python normalises the
    ///     head/tail distance by the padded width of the batch it happens to be in; with a
    ///     single-text call that is the true word count, which is what is used here so
    ///     results do not depend on batching.
    ///   - relationQueryStates: `[R, 2H]`
    /// - Returns: `[P]` logits.
    public func callAsFunction(
        wordStates: MLXArray, relationQueryStates: MLXArray, pairs: [RelationPair]
    ) -> MLXArray {
        let length = wordStates.dim(0)
        return callAsFunction(
            wordStates: wordStates.expandedDimensions(axis: 0),
            relationQueryStates: relationQueryStates,
            pairs: pairs.map { SamplePair(sample: 0, wordCount: length, relationOffset: 0, pair: $0) })
    }

    /// A pair together with the sample it belongs to.
    public struct SamplePair {
        /// Row of `wordStates`.
        public let sample: Int
        /// The sample's true word count: positions clamp to it and the head/tail distance
        /// is normalised by it, whatever the batch is padded to.
        public let wordCount: Int
        /// Row of `relationQueryStates` where this sample's relation types start.
        public let relationOffset: Int
        public let pair: RelationPair

        public init(sample: Int, wordCount: Int, relationOffset: Int, pair: RelationPair) {
            self.sample = sample
            self.wordCount = wordCount
            self.relationOffset = relationOffset
            self.pair = pair
        }
    }

    /// Score the pairs of every sample of a batch in one pass.
    ///
    /// Each pair reads only its own sample's rows, so this is the per-sample scorer with
    /// the samples' gathers flattened into one — a batch costs one small graph instead of
    /// one per sample.
    ///
    /// - Parameters:
    ///   - wordStates: `[B, Lpad, H]` word states, zero where masked
    ///   - relationQueryStates: `[ΣR, 2H]` every sample's relation query states, stacked
    /// - Returns: `[P]` logits, in `pairs` order.
    public func callAsFunction(
        wordStates: MLXArray, relationQueryStates: MLXArray, pairs: [SamplePair]
    ) -> MLXArray {
        let dtype = wordStates.dtype
        let B = wordStates.dim(0), padded = wordStates.dim(1)
        let P = pairs.count

        // Host-side indices: four endpoint rows and four prefix rows per pair.
        var endpoints = [Int32](repeating: 0, count: P * 4)
        var bounds = [Int32](repeating: 0, count: P * 4)
        var relation = [Int32](repeating: 0, count: P)
        var delta = [Float](repeating: 0, count: P)
        var distance = [Float](repeating: 0, count: P)
        var headWidth = [Float](repeating: 1, count: P)
        var tailWidth = [Float](repeating: 1, count: P)
        for (k, item) in pairs.enumerated() {
            let pair = item.pair
            let L = min(max(item.wordCount, 1), max(padded, 1))
            let row = Int32(item.sample * padded)
            let prefixRow = Int32(item.sample * (padded + 1))
            func word(_ position: Int) -> Int32 { row + Int32(min(max(position, 0), L - 1)) }
            func bound(_ position: Int) -> Int32 { prefixRow + Int32(min(max(position, 0), L)) }
            endpoints[4 * k] = word(pair.headStart)
            endpoints[4 * k + 1] = word(pair.headEnd - 1)
            endpoints[4 * k + 2] = word(pair.tailStart)
            endpoints[4 * k + 3] = word(pair.tailEnd - 1)
            bounds[4 * k] = bound(pair.headStart)
            bounds[4 * k + 1] = bound(pair.headEnd)
            bounds[4 * k + 2] = bound(pair.tailStart)
            bounds[4 * k + 3] = bound(pair.tailEnd)
            relation[k] = Int32(item.relationOffset + pair.relationIndex)
            delta[k] = Float(pair.tailStart - pair.headStart)
            distance[k] = Swift.abs(delta[k]) / Float(L)
            headWidth[k] = Float(max(pair.headEnd - pair.headStart, 1))
            tailWidth[k] = Float(max(pair.tailEnd - pair.tailStart, 1))
        }

        // [P, 4H]: head start, head end, tail start, tail end.
        let flatWords = wordStates.reshaped([B * padded, hiddenSize])
        let ends = MLX.take(flatWords, MLXArray(endpoints), axis: 0).reshaped([P, 4 * hiddenSize])
        let rel = MLX.take(relationQueryStates, MLXArray(relation), axis: 0)

        let order = MLX.sign(MLXArray(delta)).asType(dtype).reshaped([P, 1])
        let dist = MLXArray(distance).asType(dtype).reshaped([P, 1])

        let feats = MLX.concatenated([ends, rel, order, dist], axis: -1)
        var score = mlp(feats).squeezed(axis: -1)                                         // [P]

        // Span-mean content through a prefix sum (cast back to the activation dtype, as
        // the reference does).
        let prefix = MLX.concatenated(
            [MLXArray.zeros([B, 1, hiddenSize], dtype: dtype),
             wordStates.asType(.float32).cumsum(axis: 1).asType(dtype)], axis: 1)          // [B, Lpad+1, H]
        let sums = MLX.take(prefix.reshaped([B * (padded + 1), hiddenSize]), MLXArray(bounds), axis: 0)
            .reshaped([P, 4, hiddenSize])
        let headMean = (sums[0..., 1] - sums[0..., 0]) / MLXArray(headWidth).asType(dtype).reshaped([P, 1])
        let tailMean = (sums[0..., 3] - sums[0..., 2]) / MLXArray(tailWidth).asType(dtype).reshaped([P, 1])
        let headContent = headContentProjection(headMean)
        let tailContent = tailContentProjection(tailMean)
        let gate = MLX.sigmoid(relationContentGate(rel))
        let biaffine = (headContent * gate * tailContent).sum(axis: -1) / Float(hiddenSize).squareRoot()
        let linear = contentLinear(MLX.concatenated([headContent, tailContent, rel], axis: -1)).squeezed(axis: -1)
        score = score + biaffine + linear
        return score
    }
}
