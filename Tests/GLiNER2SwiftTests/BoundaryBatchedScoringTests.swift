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
// BoundaryBatchedScoringTests.swift
// The boundary decode scores per-field and per-sample work for the whole batch at once:
// choice fields inside the head's graph (`ChoiceFieldPlan`) instead of one `[1, 1, C]` head
// pass per field, and relation pairs in one scorer pass instead of one per sample. These
// tests pin that the batched scores are the scores the one-at-a-time passes produce —
// the paths Python's `_decode_choice_field` / `_decode_relations` take and the ones the
// `runtime_explicit_*` fixtures were recorded from.

import XCTest
import Foundation
import MLX
@testable import GLiNER2Swift

final class BoundaryBatchedScoringTests: XCTestCase {

    func testBatchedChoiceScoresEqualPerFieldScores() async throws {
        try TestModel.requireGPU()
        let path = try TestModel.requireBoundaryModel("small")
        let gliner = try await GLiNER2.fromPretrained(path, strict: true)
        let model = try XCTUnwrap(gliner.boundaryModel)

        let schema = gliner.createSchema()
            .entities(["person", "company"])
            .structure("ticket")
            .field("requester", dtype: "str")
            .field("urgent", dtype: "str", choices: ["yes", "no"])
            .field("priority", dtype: "str", choices: ["low", "medium", "high"])
            .field("channel", dtype: "list", choices: ["email", "phone", "chat"])
            .done()
        // Different lengths, so the second sample is padded on the word axis.
        let texts = [
            "Ticket 4821 from Maria Lopez of Acme: the invoice export is broken, this is urgent and high priority. Contact by email.",
            "John asked for a new logo, low priority.",
        ]
        let records = texts.map {
            gliner.processor.transform(text: GLiNER2.normalizeText($0), schema: schema.build(), maxLen: nil)
        }
        let batch = gliner.processor.collateBatch(records)
        let inputs = BoundaryBatchInputs.build(from: batch, metadata: schema.metadata, threshold: 0.5)
        let hidden = model.encode(batch.inputIds, attentionMask: batch.attentionMask).lastHiddenState
        let core = model.encodeCore(hiddenStates: hidden, inputs: inputs)
        let output = model.score(core)

        let plan = ChoiceFieldPlan(
            layouts: inputs.queryLayouts, metadata: schema.metadata,
            prefixTokens: (0..<batch.count).map { Array(batch.textTokens[$0].prefix(inputs.wordOffsets[$0])) })
        let spans = try XCTUnwrap(plan.spans(batch: batch.count, queries: core.queryStates.dim(1)))
        let batched = model.boundaryHead.scoreExplicitSpans(
            boundary: output.boundary, marginals: output.marginals,
            tokenStates: core.textStates, textMask: core.textMask,
            queryStates: core.queryStates, queryMask: core.queryMask,
            indices: spans.indices, validMask: spans.valid)
        let width = plan.width
        let Q = core.queryStates.dim(1)
        let batchedValues = MLX.contiguous(batched.asType(.float32)).asArray(Float.self)

        var compared = 0
        var worst: Float = 0
        for (i, bySample) in plan.present.enumerated() {
            XCTAssertEqual(bySample.count, 3, "sample \(i): every choice field must be planned")
            for (queryId, present) in bySample {
                var pairs = [Int32]()
                for item in present { pairs += [Int32(item.index), Int32(item.index + 1)] }
                let sliced = BoundaryExtractor.EncodedCore(
                    textStates: core.textStates[i..<(i + 1)], textMask: core.textMask[i..<(i + 1)],
                    queryStates: core.queryStates[i..<(i + 1), queryId..<(queryId + 1)],
                    queryMask: core.queryMask[i..<(i + 1), queryId..<(queryId + 1)])
                let single = model.scoreExplicitSpans(
                    sliced, indices: MLXArray(pairs).reshaped([1, 1, present.count, 2]))
                    .asType(.float32).reshaped([present.count]).asArray(Float.self)
                for k in 0..<present.count {
                    let value = batchedValues[(i * Q + queryId) * width + k]
                    worst = max(worst, abs(value - single[k]))
                    XCTAssertEqual(value, single[k], accuracy: 1e-3,
                                   "sample \(i) query \(queryId) choice '\(present[k].choice)'")
                    compared += 1
                }
            }
        }
        XCTAssertEqual(compared, 2 * (2 + 3 + 3))
        print("  batched vs per-field choice logits: \(compared) values, max |diff| \(worst)")
    }

    /// Relation pairs are scored for the whole batch in one pass; each must score exactly
    /// as it does through the per-sample scorer on its own unpadded word states.
    func testBatchedRelationScoresEqualPerSampleScores() async throws {
        try TestModel.requireGPU()
        let path = try TestModel.requireBoundaryModel("small")
        let gliner = try await GLiNER2.fromPretrained(path, strict: true)
        let model = try XCTUnwrap(gliner.boundaryModel)

        let schema = gliner.createSchema()
            .entities(["person", "company", "city"])
            .relations(["works_at", "located_in"])
        let texts = [
            "Tim Cook is the CEO of Apple in Cupertino. Satya Nadella leads Microsoft in Redmond, while Sundar Pichai runs Google in Mountain View.",
            "Lisa Su works at AMD in Austin.",
            "Jensen Huang founded NVIDIA in Santa Clara, and Elon Musk runs Tesla.",
        ]
        let records = texts.map {
            gliner.processor.transform(text: GLiNER2.normalizeText($0), schema: schema.build(), maxLen: nil)
        }
        let batch = gliner.processor.collateBatch(records)
        let inputs = BoundaryBatchInputs.build(from: batch, metadata: schema.metadata, threshold: 0.5)
        let hidden = model.encode(batch.inputIds, attentionMask: batch.attentionMask).lastHiddenState
        let core = model.encodeCore(hiddenStates: hidden, inputs: inputs)
        let readback = BoundaryReadback(output: model.score(core), settings: model.settings)

        var proposals: [(sample: Int, proposal: GLiNER2.RelationProposal)] = []
        for i in 0..<batch.count {
            let wordCount = max(batch.startMappings[i].count + inputs.wordOffsets[i], 1)
            if let proposal = gliner.proposeRelations(
                settings: model.settings, readback: readback, sample: i,
                layout: inputs.queryLayouts[i], metadata: schema.metadata, wordCount: wordCount) {
                proposals.append((i, proposal))
            }
        }
        XCTAssertGreaterThanOrEqual(proposals.count, 2, "need pairs in at least two samples")
        let batched = try XCTUnwrap(gliner.scoreRelations(model: model, core: core, proposals: proposals)).values()

        var cursor = 0
        var worst: Float = 0
        for (i, proposal) in proposals {
            let queryStates = core.queryStates[i]
            let heads = MLX.take(queryStates, MLXArray(proposal.specs.map { Int32($0.headQuery) }), axis: 0)
            let tails = MLX.take(queryStates, MLXArray(proposal.specs.map { Int32($0.tailQuery) }), axis: 0)
            let relationStates = model.settings.directionalRelationStates
                ? MLX.concatenated([heads, tails], axis: -1) : (heads + tails) / 2
            let logits = model.relationScorer(
                wordStates: core.textStates[i][0..<proposal.wordCount],
                relationQueryStates: relationStates, pairs: proposal.pairs)
            let single = MLX.sigmoid(logits.asType(.float32) / model.settings.relationTemperature)
                .asArray(Float.self)
            XCTAssertEqual(single.count, proposal.pairs.count)
            for k in 0..<single.count {
                worst = max(worst, abs(batched[cursor + k] - single[k]))
                XCTAssertEqual(batched[cursor + k], single[k], accuracy: 1e-4, "sample \(i) pair \(k)")
            }
            cursor += single.count
        }
        XCTAssertEqual(cursor, batched.count)
        print("  batched vs per-sample relation probabilities: \(cursor) pairs, max |diff| \(worst)")
    }
}
