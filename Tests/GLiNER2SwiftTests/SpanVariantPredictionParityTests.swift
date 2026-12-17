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
// SpanVariantPredictionParityTests.swift
// End-to-end prediction parity of the v1 checkpoints that use the `count_lstm` counting
// layer — gliner2-large-v1 (deberta-v3-large) and gliner2-multi-v1 (mdeberta-v3-base) —
// against Python GLiNER2. gliner2-base-v1 (`count_lstm_v2`) has its own gate,
// PredictionParityTests.
//
// The corpora are the base corpus' texts and schemas re-recorded on each checkpoint:
//   Tests/GLiNER2SwiftTests/Fixtures/prediction_corpus_span/<size>/corpus.json
//   (regenerate: <GLiNER2>/.venv/bin/python scripts/generate_prediction_corpus.py
//    --model fastino/gliner2-<size>-v1)
//
// Model selection per size (large / multi):
//   GLINER2_MODEL_DIR_<SIZE>   any loadable directory (raw fp32 snapshot, or a converted
//                              directory from scripts/convert_weights.py)
//   otherwise the raw HuggingFace snapshot from the cache (fp32).
//   GLINER2_SPAN_PARITY_SIZES  comma-separated subset to run (default: every size whose
//                              corpus and model are present)
//
// The gate is defined on fp32: the raw snapshots and an fp32 conversion match on every
// case. An fp16 conversion of gliner2-multi-v1 matches on 58 of 60 — one more duplicate
// mention with saturated scores (`ner_repeated_mention`) and one derived borderline case,
// whose threshold sits 0.01 from a score that fp16 moves by 0.012.

import XCTest
import Foundation
@testable import GLiNER2Swift

final class SpanVariantPredictionParityTests: XCTestCase {

    /// Tier-C: confidences may drift this far from the Python fp32 reference (fp16 models).
    private let confidenceTolerance: Double = 0.02

    private static func corpusURL(_ size: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/prediction_corpus_span/\(size)/corpus.json")
    }

    /// The directory to test for a size, or nil when none is available (the size is skipped).
    /// An override that is not a model directory fails rather than falling back: see
    /// `BoundaryPredictionParityTests.modelDirectory`.
    static func modelDirectory(_ size: String) -> String? {
        let fm = FileManager.default
        let variable = "GLINER2_MODEL_DIR_\(size.uppercased())"
        if let override = ProcessInfo.processInfo.environment[variable] {
            let weights = URL(fileURLWithPath: override).appendingPathComponent("model.safetensors").path
            guard fm.fileExists(atPath: weights) else {
                XCTFail("\(variable)=\(override) is not a model directory (no model.safetensors)")
                return nil
            }
            return override
        }
        let snapshots = fm.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub")
            .appendingPathComponent("models--fastino--gliner2-\(size)-v1")
            .appendingPathComponent("snapshots")
        let entries = (try? fm.contentsOfDirectory(at: snapshots, includingPropertiesForKeys: nil)) ?? []
        return entries.sorted { $0.path < $1.path }
            .first { fm.fileExists(atPath: $0.appendingPathComponent("model.safetensors").path) }?
            .path
    }

    // MARK: - Duplicate mentions with saturated scores
    //
    // `ner_long_text` is one sentence repeated twelve times. Python reports each surface
    // form once, at its highest-scoring occurrence, and lists a label's mentions by
    // descending confidence. On these two checkpoints the occurrences score within one or
    // two float32 ulps of each other just below 1.0 (0.99999970 vs 0.99999976), so which
    // occurrence wins — and the order of two such mentions — is decided by the last bit of
    // `sigmoid`, where PyTorch and MLX differ. (gliner2-base-v1 does not show this: there
    // every occurrence is exactly 1.0 and the first one wins on both sides.)
    //
    // That it is the tie and nothing else was checked on the same text with labels that do
    // not saturate: Swift and Python then keep the same occurrence, confidences within 2e-6.
    //
    // So for these cases the comparison is: same surface forms per label, confidences
    // within tolerance, and every reported span really is an occurrence of its text.
    private static let saturatedDuplicateCases: Set<String> = ["ner_long_text"]

    /// Drop the choice of occurrence from an entity result: mentions lose `start` / `end`
    /// once those are verified to delimit the mention's text in `source`, and are ordered
    /// by text. A span that is not such an occurrence is left untouched, so the diff still
    /// reports it.
    static func withoutOccurrenceChoice(_ value: JSONValue, source: String) -> JSONValue {
        guard case .object(var root) = value, case .object(let entities)? = root["entities"] else {
            return value
        }
        let scalars = Array(source.unicodeScalars)
        func surface(_ mention: JSONValue) -> String {
            if case .object(let fields) = mention, case .string(let text)? = fields["text"] { return text }
            return ""
        }
        var relaxed: [String: JSONValue] = [:]
        for (label, list) in entities {
            guard case .array(let mentions) = list else {
                relaxed[label] = list
                continue
            }
            let stripped: [JSONValue] = mentions.map { mention in
                guard case .object(var fields) = mention,
                      case .string(let text)? = fields["text"],
                      case .number(let start)? = fields["start"],
                      case .number(let end)? = fields["end"],
                      start >= 0, start < end, Int(end) <= scalars.count
                else { return mention }
                var slice = String.UnicodeScalarView()
                slice.append(contentsOf: scalars[Int(start)..<Int(end)])
                guard String(slice) == text else { return mention }
                fields["start"] = nil
                fields["end"] = nil
                return .object(fields)
            }
            relaxed[label] = .array(stripped.sorted { surface($0) < surface($1) })
        }
        root["entities"] = .object(relaxed)
        return .object(root)
    }

    // MARK: - The gate

    func testCountLSTMCheckpointsMatchPython() async throws {
        try TestModel.requireGPU()
        let requested = ProcessInfo.processInfo.environment["GLINER2_SPAN_PARITY_SIZES"]?
            .split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        let sizes = requested ?? ["large", "multi"]

        var ran = 0
        for size in sizes {
            let url = Self.corpusURL(size)
            guard FileManager.default.fileExists(atPath: url.path) else {
                print("  [skip] no span corpus for \(size) at \(url.path)")
                continue
            }
            guard let modelPath = Self.modelDirectory(size) else {
                print("  [skip] no gliner2-\(size)-v1 model directory")
                continue
            }
            let corpus = try JSONDecoder().decode(PredictionParityTests.Corpus.self, from: Data(contentsOf: url))
            let model = try await GLiNER2.fromPretrained(modelPath, strict: true)
            XCTAssertEqual(model.config.architecture, .span, "\(size): not a span checkpoint")
            XCTAssertEqual(model.config.countingLayer, .countLSTM, "\(size): not a count_lstm checkpoint")
            ran += 1

            var failures: [String] = []
            for testCase in corpus.cases {
                let schema = PredictionParityTests.buildSchema(testCase.schema)
                let actual = model.extract(
                    text: testCase.text, schema: schema, threshold: Float(testCase.threshold),
                    includeConfidence: true, includeSpans: true)
                var expected = testCase.expected
                var produced = JSONValue(swiftValue: actual)
                if Self.saturatedDuplicateCases.contains(testCase.name) {
                    expected = Self.withoutOccurrenceChoice(expected, source: testCase.text)
                    produced = Self.withoutOccurrenceChoice(produced, source: testCase.text)
                }
                let mismatches = PredictionParityTests.diff(
                    expected: expected, actual: produced,
                    path: testCase.name, confidenceTolerance: confidenceTolerance)
                if !mismatches.isEmpty {
                    failures.append("\(size)/\(testCase.name):\n        "
                                    + mismatches.prefix(6).joined(separator: "\n        "))
                }
            }
            print("""

                === GLiNER2 v1 prediction parity vs Python (\(corpus.model)) ===
                  model dir:         \(modelPath)
                  counting layer:    \(model.config.countingLayer.rawValue)
                  cases:             \(corpus.cases.count)
                  passing:           \(corpus.cases.count - failures.count)
                  FAILURES:          \(failures.count)
                """)
            XCTAssertTrue(failures.isEmpty,
                          "\(size): Swift predictions diverge from Python in \(failures.count) case(s):\n\n"
                          + failures.joined(separator: "\n\n"))
        }
        if ran == 0 {
            throw XCTSkip("no count_lstm corpus + model pair available; see the header for the env vars")
        }
    }
}
