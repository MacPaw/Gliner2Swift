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
// KnownSpansTests.swift
// `scoreKnownSpans` against Python gliner2 2.2 (scripts/generate_known_span_fixtures.py), and
// `AdapterSwitch`: the adapter changes the scores, switching it off gives the base model back.

import XCTest
import Foundation
import MLX
@testable import GLiNER2Swift

final class KnownSpansTests: XCTestCase {
    private struct Fixture: Decodable {
        struct Case: Decodable { let text: String; let spans: [[Int]]; let logits: [[Float]] }
        let labels: [String]
        let cases: [Case]
    }

    private func fixture() throws -> Fixture {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/known_spans_small.json")
        return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    }

    private func scores(_ model: GLiNER2, _ fixture: Fixture) -> [[[Float]?]] {
        fixture.cases.map { c in
            model.scoreKnownSpans(text: c.text, labels: fixture.labels, spans: c.spans.map { $0[0]..<$0[1] })
        }
    }

    func testKnownSpanScoresMatchPython() async throws {
        try TestModel.requireGPU()
        let model = try await GLiNER2.fromPretrained(try TestModel.requireBoundaryModel("small"), strict: true)
        let fixture = try fixture()
        var compared = 0
        var worst: Float = 0
        for (c, ours) in zip(fixture.cases, scores(model, fixture)) {
            XCTAssertEqual(ours.count, c.logits.count)
            for (row, expected) in zip(ours, c.logits) {
                let row = try XCTUnwrap(row)
                for (label, (a, b)) in zip(fixture.labels, zip(row, expected)) {
                    XCTAssertEqual(a, b, accuracy: 0.01, "\(c.text) \(label)")
                    worst = max(worst, abs(a - b)); compared += 1
                }
            }
        }
        XCTAssertGreaterThan(compared, 0)
        print("  known spans vs Python: \(compared) logits, max |diff| \(worst)")
    }

    func testSpanOutsideTheTextHasNoScore() async throws {
        try TestModel.requireGPU()
        let model = try await GLiNER2.fromPretrained(try TestModel.requireBoundaryModel("small"), strict: true)
        let out = model.scoreKnownSpans(text: "Anna met Tom.", labels: ["person"], spans: [0..<4, 500..<510])
        XCTAssertNotNil(out[0])
        XCTAssertNil(out[1])
    }

    func testAdapterSwitchesOnAndOff() async throws {
        try TestModel.requireGPU()
        let model = try await GLiNER2.fromPretrained(try TestModel.requireBoundaryModel("small"), strict: true)
        let fixture = try fixture()
        let before = scores(model, fixture)

        // A random rank-2 adapter on one encoder matrix.
        let weights = try loadArrays(url: try XCTUnwrap(model.baseWeightsUrl))
        let key = try XCTUnwrap(weights.keys.sorted().first {
            $0.hasPrefix("encoder.") && $0.hasSuffix("query_proj.weight")
        })
        let shape = try XCTUnwrap(weights[key]).shape
        let path = String(key.dropLast(".weight".count))
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try save(arrays: [
            path + ".lora_A": MLXRandom.normal([2, shape[1]], key: MLXRandom.key(1)),
            path + ".lora_B": MLXRandom.normal([shape[0], 2], key: MLXRandom.key(2)),
        ], url: dir.appendingPathComponent("adapter_weights.safetensors"))
        try Data(#"{"adapter_type":"lora","adapter_version":"1.0","lora_r":2,"lora_alpha":2,"lora_dropout":0,"target_modules":["encoder"]}"#.utf8)
            .write(to: dir.appendingPathComponent("adapter_config.json"))

        let adapter = try AdapterSwitch(model: model, adapterDirectory: dir.path)
        XCTAssertEqual(adapter.changed, 1)
        XCTAssertEqual(scores(model, fixture), before, "loading the adapter leaves it off")
        adapter.use(true)
        XCTAssertNotEqual(scores(model, fixture), before)
        adapter.use(false)
        XCTAssertEqual(scores(model, fixture), before)
    }
}
