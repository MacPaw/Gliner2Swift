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
// CountingLayerTests.swift
// The counting layer of a v1 (span) checkpoint comes in variants, named by
// `counting_layer` in config.json: count_lstm (gliner2-large-v1, gliner2-multi-v1) and
// count_lstm_v2 (gliner2-base-v1). These tests pin that the configured variant is the one
// built, loaded and required — a wrong one runs on random weights without any error.
// None of them needs a model on disk; the end-to-end gate is
// SpanVariantPredictionParityTests.

import XCTest
import MLX
import MLXNN
@testable import GLiNER2Swift

final class CountingLayerTests: XCTestCase {

    private func config(_ json: String) throws -> ExtractorConfig {
        try ExtractorConfig.load(from: Data(json.utf8))
    }

    // MARK: - Config

    func testCountingLayerIsReadFromConfig() throws {
        XCTAssertEqual(try config(#"{"counting_layer": "count_lstm"}"#).countingLayer, .countLSTM)
        XCTAssertEqual(try config(#"{"counting_layer": "count_lstm_v2"}"#).countingLayer, .countLSTMv2)
        XCTAssertEqual(try config("{}").countingLayer, .countLSTMv2)
    }

    /// A variant this package does not implement must not fall back to another one.
    func testUnknownOrUnportedCountingLayerIsRejected() {
        for value in ["count_lstm_moe", "count_lstm_v3", "CountLSTM", ""] {
            XCTAssertThrowsError(try config(#"{"counting_layer": "\#(value)"}"#), value) { error in
                XCTAssertTrue("\(error)".contains("unsupported counting_layer"), "\(error)")
            }
        }
    }

    /// A GLiNER2.5 checkpoint has no counting layer, so the key is not validated there.
    func testBoundaryCheckpointIgnoresCountingLayer() {
        XCTAssertNoThrow(try config(#"{"architecture": "boundary", "counting_layer": "count_lstm_moe"}"#))
    }

    // MARK: - Model structure

    func testSpanExtractorBuildsTheConfiguredVariant() {
        XCTAssertTrue(SpanExtractor(config: ExtractorConfig()).countEmbed is CountLSTMv2)
        XCTAssertTrue(SpanExtractor(config: ExtractorConfig(countingLayer: .countLSTMv2)).countEmbed is CountLSTMv2)
        XCTAssertTrue(SpanExtractor(config: ExtractorConfig(countingLayer: .countLSTM)).countEmbed is CountLSTM)
    }

    /// `countEmbed` is stored as an existential; `Module` reflection must still see through
    /// it, or `parameters()`, `freeze()` and `update(parameters:)` would skip the layer.
    func testCountEmbedParametersAreVisibleToModuleReflection() {
        func countEmbedKeys(_ layer: ExtractorConfig.CountingLayerType) -> [String] {
            SpanExtractor(config: ExtractorConfig(countingLayer: layer))
                .parameters().flattened().map(\.0).filter { $0.hasPrefix("countEmbed.") }
        }
        let v1 = countEmbedKeys(.countLSTM)
        XCTAssertTrue(v1.contains { $0.hasPrefix("countEmbed.projector.") }, "\(v1)")
        XCTAssertTrue(v1.contains { $0.hasPrefix("countEmbed.gru.") }, "\(v1)")
        XCTAssertFalse(v1.contains { $0.hasPrefix("countEmbed.transformer.") }, "\(v1)")

        let v2 = countEmbedKeys(.countLSTMv2)
        XCTAssertTrue(v2.contains { $0.hasPrefix("countEmbed.transformer.") }, "\(v2)")
        XCTAssertFalse(v2.contains { $0.hasPrefix("countEmbed.projector.") }, "\(v2)")
    }

    // MARK: - Keys

    func testProjectorKeysAreRemapped() {
        XCTAssertEqual(Extractor.mapRawKey("count_embed.projector.0.weight"), "countEmbed.projector.0.weight")
        XCTAssertEqual(Extractor.mapRawKey("count_embed.projector.2.bias"), "countEmbed.projector.2.bias")
        // LoRA pairs are addressed by module path, without the tensor suffix.
        XCTAssertEqual(Extractor.mapRawKey("count_embed.projector.2"), "countEmbed.projector.2")

        let sanitized = Extractor.sanitize(weights: [
            "span_rep.span_rep_layer.project_start.0.weight": MLXArray(0),
            "count_embed.projector.0.weight": MLXArray(0),
            "count_embed.gru.weight_ih_l0": MLXArray(0),
        ])
        XCTAssertNotNil(sanitized["countEmbed.projector.0.weight"])
        XCTAssertNotNil(sanitized["countEmbed.gru.weightIH"])
    }

    func testStrictLoadRequiresTheWeightsOfTheConfiguredVariant() {
        let v1 = SpanExtractor(config: ExtractorConfig(countingLayer: .countLSTM)).requiredWeightKeys().families
        XCTAssertTrue(v1.contains("countEmbed.projector."))
        XCTAssertFalse(v1.contains("countEmbed.transformer."))

        let v2 = SpanExtractor(config: ExtractorConfig()).requiredWeightKeys().families
        XCTAssertTrue(v2.contains("countEmbed.transformer."))
        XCTAssertFalse(v2.contains("countEmbed.projector."))
    }

    /// config.json and model.safetensors disagreeing about the variant is an error on every
    /// load path, strict or not.
    func testCheckpointOfAnotherVariantIsRejected() {
        let projector = ["countEmbed.projector.0.weight": MLXArray(0)]
        let transformer = ["countEmbed.transformer.inProjector.weight": MLXArray(0)]

        let v1 = SpanExtractor(config: ExtractorConfig(countingLayer: .countLSTM))
        XCTAssertNoThrow(try v1.verifyHeadVariant(projector))
        XCTAssertThrowsError(try v1.verifyHeadVariant(transformer)) { error in
            XCTAssertTrue("\(error)".contains("carries count_lstm_v2 weights"), "\(error)")
        }

        let v2 = SpanExtractor(config: ExtractorConfig())
        XCTAssertNoThrow(try v2.verifyHeadVariant(transformer))
        XCTAssertThrowsError(try v2.verifyHeadVariant(projector)) { error in
            XCTAssertTrue("\(error)".contains("carries count_lstm weights"), "\(error)")
        }

        // Nothing to compare against (e.g. an encoder-only file): not this check's business.
        XCTAssertNoThrow(try v1.verifyHeadVariant(["encoder.embeddings.LayerNorm.weight": MLXArray(0)]))
        XCTAssertNoThrow(try v2.verifyHeadVariant([:]))
    }

    // MARK: - CountLSTM forward

    /// Deterministic, non-trivial values of a given shape.
    private func tensor(_ shape: [Int], seed: Double) -> MLXArray {
        let count = shape.reduce(1, *)
        return MLXArray((0..<count).map { Float(sin(Double($0) * 0.37 + seed) * 0.5) }).reshaped(shape)
    }

    /// Loads a full `count_lstm` weight set and checks the output against the reference
    /// written out by hand (gliner2/layers.py:CountLSTM):
    ///
    ///     output = gru(pos_embedding[0..<count] expanded over fields, h0 = pc_emb)
    ///     return projector(cat([output, pc_emb expanded], dim=-1))
    ///
    /// It fails if the projector weights are not picked up (random init stays), if the
    /// concatenation order is swapped, or if the two Linear layers are crossed.
    func testCountLSTMLoadsItsWeightsAndMatchesTheReferenceFormula() {
        let d = 6, fields = 3, count = 4
        let weights: [String: MLXArray] = [
            "countEmbed.posEmbedding.weight": tensor([20, d], seed: 0.1),
            "countEmbed.gru.weightIH": tensor([3 * d, d], seed: 0.2),
            "countEmbed.gru.weightHH": tensor([3 * d, d], seed: 0.3),
            "countEmbed.gru.biasIH": tensor([3 * d], seed: 0.4),
            "countEmbed.gru.biasHH": tensor([3 * d], seed: 0.5),
            "countEmbed.projector.0.weight": tensor([4 * d, 2 * d], seed: 0.6),
            "countEmbed.projector.0.bias": tensor([4 * d], seed: 0.7),
            "countEmbed.projector.2.weight": tensor([d, 4 * d], seed: 0.8),
            "countEmbed.projector.2.bias": tensor([d], seed: 0.9),
        ]
        let layer = CountLSTM(hiddenSize: d, maxCount: 20)
        layer.loadWeights(weights, prefix: "countEmbed")

        let pcEmb = tensor([fields, d], seed: 1.3)
        let actual = layer(pcEmb, goldCountVal: count)
        XCTAssertEqual(actual.shape, [count, fields, d])

        // Reference GRU (PyTorch gate order r, z, n), one step per count index.
        func w(_ key: String) -> MLXArray { weights["countEmbed." + key]! }
        func gate(_ x: MLXArray, _ index: Int) -> MLXArray { x[0..., (index * d)..<((index + 1) * d)] }
        var h = pcEmb
        var steps: [MLXArray] = []
        for step in 0..<count {
            let x = MLX.broadcast(w("posEmbedding.weight")[step].expandedDimensions(axis: 0), to: [fields, d])
            let gi = MLX.matmul(x, w("gru.weightIH").T) + w("gru.biasIH")
            let gh = MLX.matmul(h, w("gru.weightHH").T) + w("gru.biasHH")
            let r = MLX.sigmoid(gate(gi, 0) + gate(gh, 0))
            let z = MLX.sigmoid(gate(gi, 1) + gate(gh, 1))
            let n = MLX.tanh(gate(gi, 2) + r * gate(gh, 2))
            h = (1 - z) * n + z * h
            steps.append(h)
        }
        let output = MLX.stacked(steps, axis: 0)                              // [count, fields, d]
        let joined = MLX.concatenated([output, MLX.broadcast(pcEmb, to: [count, fields, d])], axis: -1)
        let hidden = MLX.maximum(
            MLX.matmul(joined, w("projector.0.weight").T) + w("projector.0.bias"), MLXArray(Float(0)))
        let expected = MLX.matmul(hidden, w("projector.2.weight").T) + w("projector.2.bias")

        let maxDiff = MLX.abs(actual - expected).max().item(Float.self)
        XCTAssertLessThan(maxDiff, 1e-5, "CountLSTM diverges from the reference formula")
    }

    func testCountLSTMZeroCountAndCap() {
        let layer = CountLSTM(hiddenSize: 6, maxCount: 20)
        XCTAssertEqual(layer(tensor([3, 6], seed: 0.2), goldCountVal: 0).shape, [0, 3, 6])
        XCTAssertEqual(layer(tensor([3, 6], seed: 0.2), goldCountVal: 50).shape, [20, 3, 6])
    }
}
