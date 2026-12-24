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
// GLiNER2+KnownSpans.swift

import Foundation
import MLX

extension GLiNER2 {
    /// Scores spans the caller already knows against every entity label, in one encoder pass
    /// (Python, gliner2 2.2: `boundary_head.score_explicit_spans`). `spans` are Unicode-scalar offsets, half open.
    /// Returns `[span][label]` logits in the order of `labels`; nil for a span that covers no word.
    public func scoreKnownSpans(text: String, labels: [String], spans: [Range<Int>]) -> [[Float]?] {
        guard let boundary = boundaryModel, !spans.isEmpty else { return spans.map { _ in nil } }
        let schema = createSchema().entities(labels)
        let record = processor.transform(text: Self.normalizeText(text), schema: schema.build(), maxLen: nil)
        let batch = processor.collateBatch([record])
        guard !batch.isEmpty else { return spans.map { _ in nil } }
        let inputs = BoundaryBatchInputs.build(from: batch, metadata: schema.metadata, threshold: 0.5)
        let starts = batch.startMappings[0], ends = batch.endMappings[0], offset = inputs.wordOffsets[0]
        let words: [(Int, Int)?] = spans.map { span in
            let hit = starts.indices.filter { starts[$0] < span.upperBound && ends[$0] > span.lowerBound }
            guard let first = hit.first, let last = hit.last else { return nil }
            return (first + offset, last + 1 + offset)
        }
        guard let filler = words.compactMap({ $0 }).first else { return spans.map { _ in nil } }
        let core = boundary.encodeCore(hiddenStates: encodeBatch(batch), inputs: inputs)
        let Q = core.queryStates.dim(1), C = spans.count
        var flat: [Int32] = []
        flat.reserveCapacity(Q * C * 2)
        for _ in 0..<Q { for w in words { let (s, e) = w ?? filler; flat.append(Int32(s)); flat.append(Int32(e)) } }
        let logits = boundary.boundaryHead.scorePooledSpans(
            tokenStates: core.textStates, textMask: core.textMask,
            queryStates: core.queryStates, queryMask: core.queryMask,
            indices: MLXArray(flat).reshaped([1, Q, C, 2])).asType(.float32)
        let values = logits.asArray(Float.self)
        let order = inputs.queryLayouts[0].map(\.roleName)
        let slot = labels.map { order.firstIndex(of: $0) }
        var out: [[Float]?] = []
        for (c, w) in words.enumerated() {
            guard w != nil else { out.append(nil); continue }
            var row: [Float] = []
            for q in slot { row.append(q.map { values[$0 * C + c] } ?? -Float.infinity) }
            out.append(row)
        }
        return out
    }
}
