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
// BoundaryWeightCoverageTests.swift
// Loads every available GLiNER2.5 directory and checks, by content, that the loaded model
// and the checkpoint agree tensor for tensor:
//
//   * every parameter of the Swift module tree holds the values of a checkpoint tensor
//     (nothing is left at its random initialization), and
//   * every checkpoint tensor ends up in a parameter (nothing on disk is dead weight).
//
// `strict: true` only checks that one key per head family exists; this is the exhaustive
// version. Matching is by content fingerprint (element count, min, max, mean |x|), not by
// name, so it does not depend on how the encoder renames its keys.
//
//   GLINER25_COVERAGE_DIRS   optional comma-separated list of model directories to check
//                            instead of the defaults (raw snapshots + `out/gliner25_*`).

import XCTest
import Foundation
import MLX
import MLXNN
@testable import GLiNER2Swift

final class BoundaryWeightCoverageTests: XCTestCase {

    private struct Fingerprint: Hashable, CustomStringConvertible {
        let count: Int
        let minimum: Float
        let maximum: Float
        /// Mean absolute value, rounded so that reduction order cannot split a match.
        let meanAbs: Float

        init(_ array: MLXArray) {
            let values = array.asType(.float32)
            count = array.size
            minimum = values.min().item(Float.self)
            maximum = values.max().item(Float.self)
            let mean = MLX.abs(values).mean().item(Float.self)
            // 4 significant digits: far coarser than summation-order noise, far finer than
            // the distance between two different trained tensors with equal min and max.
            let magnitude = mean == 0 ? Float(1) : pow(10, floor(log10(Swift.abs(mean))) - 3)
            meanAbs = (mean / magnitude).rounded() * magnitude
        }

        var description: String { "n=\(count) min=\(minimum) max=\(maximum) mean|x|=\(meanAbs)" }
    }

    private static func defaultDirectories() -> [String] {
        let repo = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        var dirs: [String] = []
        for size in ["small", "base", "multi"] {
            if let raw = TestModel.boundaryModelPath(size) { dirs.append(raw) }
            for kind in ["fp16", "int8"] {
                let converted = repo.appendingPathComponent("out/gliner25_\(size)_mlx_\(kind)").path
                if FileManager.default.fileExists(atPath: converted + "/model.safetensors") {
                    dirs.append(converted)
                }
            }
        }
        return dirs
    }

    func testEveryParameterComesFromTheCheckpointAndEveryTensorIsUsed() async throws {
        try TestModel.requireGPU()
        let dirs = ProcessInfo.processInfo.environment["GLINER25_COVERAGE_DIRS"]?
            .split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
            ?? Self.defaultDirectories()
        guard !dirs.isEmpty else { throw XCTSkip("no GLiNER2.5 model directory available") }

        for dir in dirs {
            let model = try await GLiNER2.fromPretrained(dir, strict: true)
            XCTAssertEqual(model.config.architecture, .boundary, "\(dir): not a boundary checkpoint")
            let checkpoint = Extractor.sanitize(weights: try loadArrays(
                url: URL(fileURLWithPath: dir).appendingPathComponent("model.safetensors")))
            let parameters = model.model.parameters().flattened()

            var onDisk: [Fingerprint: [String]] = [:]
            for (key, value) in checkpoint { onDisk[Fingerprint(value), default: []].append(key) }
            var inModel: [Fingerprint: [String]] = [:]
            for (key, value) in parameters { inModel[Fingerprint(value), default: []].append(key) }

            var unused: [String] = []      // on disk, in no parameter
            var unsourced: [String] = []   // a parameter no checkpoint tensor explains
            for (print, keys) in onDisk {
                let matched = inModel[print]?.count ?? 0
                if keys.count > matched { unused += keys.sorted().suffix(keys.count - matched).map { "\($0) [\(print)]" } }
            }
            for (print, keys) in inModel {
                let matched = onDisk[print]?.count ?? 0
                if keys.count > matched { unsourced += keys.sorted().suffix(keys.count - matched).map { "\($0) [\(print)]" } }
            }

            var dtypes: [String: Int] = [:]
            var bytes = 0
            for (key, value) in parameters {
                let group = key.hasPrefix("encoder.") ? "encoder" : "head"
                dtypes["\(group):\(value.dtype)", default: 0] += value.size
                bytes += value.nbytes
            }
            print("""

                === weight coverage: \(dir)
                  checkpoint tensors: \(checkpoint.count)   module parameters: \(parameters.count)
                  parameter bytes:    \(bytes / 1_048_576) MB   elements by dtype: \(dtypes.sorted { $0.key < $1.key })
                  on disk but unused: \(unused.count)
                  parameters not from the checkpoint: \(unsourced.count)
                """)
            for line in unused.sorted() { print("    [unused]    \(line)") }
            for line in unsourced.sorted() { print("    [unsourced] \(line)") }

            XCTAssertTrue(unsourced.isEmpty,
                          "\(dir): \(unsourced.count) parameter(s) do not hold checkpoint values")
            XCTAssertTrue(unused.isEmpty,
                          "\(dir): \(unused.count) checkpoint tensor(s) are not loaded into any parameter")
        }
    }
}
