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
// BoundaryBatchParityTests.swift
// End-to-end parity of `batchExtract` on the GLiNER2.5 checkpoints: every text of a
// mixed-length, two-batch set must come out as Python's result for that text.
//
// `BoundaryPredictionParityTests` runs one text per call, which never exercises padding on
// the word and query axes, the batch-wide choice-field and relation scoring, or the
// look-ahead pipeline between batches. This gate does, over twelve schemas (entities,
// relations, legacy and record structures, choice fields, classification, combinations).
//
// The reference is Python's SINGLE-text result per text. Python's own `batch_extract`
// equals it for everything except relations, whose distance feature it normalises by the
// padded width of the batch (see `SparseRelationScorer`); Swift uses the text's own length,
// so a text scores the same alone or in any batch.
//
//   Tests/GLiNER2SwiftTests/Fixtures/prediction_corpus_boundary/<size>/batch_corpus.json
//   (regenerate: <gliner2-ref>/.venv/bin/python scripts/generate_batch_corpus.py
//    --model fastino/gliner2.5-<size>-v1)
//
// Model selection and env vars are those of `BoundaryPredictionParityTests`.

import XCTest
import Foundation
@testable import GLiNER2Swift

final class BoundaryBatchParityTests: XCTestCase {

    private struct BatchCorpus: Decodable {
        struct Group: Decodable {
            let name: String
            let schema: PredictionParityTests.SchemaSpec
            let threshold: Double
            let expected: [JSONValue]
        }
        let model: String
        let batchSize: Int
        let texts: [String]
        let groups: [Group]

        enum CodingKeys: String, CodingKey {
            case model, texts, groups
            case batchSize = "batch_size"
        }
    }

    func testBatchExtractMatchesPythonPerText() async throws {
        try TestModel.requireGPU()
        let requested = ProcessInfo.processInfo.environment["GLINER25_PARITY_SIZES"]?
            .split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        var ran = 0
        for size in requested ?? ["small", "base", "multi"] {
            let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("Fixtures/prediction_corpus_boundary/\(size)/batch_corpus.json")
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            guard let modelPath = ProcessInfo.processInfo.environment["GLINER25_MODEL_DIR_\(size.uppercased())"]
                    ?? TestModel.boundaryModelPath(size) else {
                print("  [skip] no gliner2.5-\(size) model directory")
                continue
            }
            let corpus = try JSONDecoder().decode(BatchCorpus.self, from: Data(contentsOf: url))
            let model = try await GLiNER2.fromPretrained(modelPath, strict: true)
            // fp32 reproduces the reference to float noise; an fp16 or int8 directory gets
            // the same band as the single-text gate.
            let tolerance = TestModel.isFloat16Checkpoint(at: modelPath) || model.model.isQuantized ? 0.02 : 2e-3
            ran += 1

            var failures: [String] = []
            for group in corpus.groups {
                XCTAssertEqual(group.expected.count, corpus.texts.count, "\(size)/\(group.name): fixture shape")
                let schema = PredictionParityTests.buildSchema(group.schema)
                let batch = model.batchExtract(
                    texts: corpus.texts, schema: schema, batchSize: corpus.batchSize,
                    threshold: Float(group.threshold), includeConfidence: true, includeSpans: true)
                XCTAssertEqual(batch.count, corpus.texts.count)
                for (index, result) in batch.enumerated() where index < group.expected.count {
                    let mismatches = PredictionParityTests.diff(
                        expected: group.expected[index], actual: JSONValue(swiftValue: result),
                        path: "\(size)/\(group.name)/text\(index)", confidenceTolerance: tolerance)
                    failures.append(contentsOf: mismatches.prefix(3))
                }
            }
            print("""

                === GLiNER2.5 batch parity vs Python (\(corpus.model)) ===
                  model dir:  \(modelPath)
                  schemas:    \(corpus.groups.count)   texts per schema: \(corpus.texts.count)   batch size: \(corpus.batchSize)
                  tolerance:  \(tolerance)
                  mismatches: \(failures.count)
                """)
            XCTAssertTrue(failures.isEmpty,
                          "\(size): batchExtract diverges from Python's per-text results:\n  "
                          + failures.prefix(12).joined(separator: "\n  "))
        }
        if ran == 0 {
            throw XCTSkip("no GLiNER2.5 batch corpus + model pair available")
        }
    }
}
