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
// AdapterSwitch.swift

import Foundation
import MLX

/// Base weights and the same weights with one adapter merged, both in memory; tensors the adapter
/// does not touch (the word embeddings above all) are shared. `use` swaps references, nothing is read again.
public final class AdapterSwitch {
    let model: GLiNER2
    let base: [String: MLXArray]
    let adapted: [String: MLXArray]
    public let changed: Int
    public private(set) var isOn = false

    public init(model: GLiNER2, adapterDirectory: String) throws {
        guard let weights = model.baseWeightsUrl, !model.model.isQuantized else {
            throw GLiNER2Error.weightLoadingFailed("an adapter needs the model's unquantized weights")
        }
        let ad = URL(fileURLWithPath: adapterDirectory)
        let raw = try loadArrays(url: weights)
        let lora = try loadArrays(url: ad.appendingPathComponent("adapter_weights.safetensors"))
        var merged = raw
        let config = try LoRAAdapterConfig.load(from: ad)
        changed = mergeLoRAWeights(into: &merged, adapterWeights: lora, config: config)
        let pairs = lora.keys.filter { $0.hasSuffix(".lora_A") }.count
        guard changed == pairs else { throw GLiNER2Error.weightLoadingFailed("adapter: \(changed) of \(pairs) pairs found their weight") }
        // the delta is computed at the wider type, the result keeps the checkpoint's own
        for (key, value) in raw { if let m = merged[key], m.dtype != value.dtype { merged[key] = m.asType(value.dtype) } }
        base = Extractor.sanitize(weights: raw); adapted = Extractor.sanitize(weights: merged)
        self.model = model
        eval(Array(base.values)); eval(Array(adapted.values))
        load(base)
    }

    private func load(_ weights: [String: MLXArray]) {
        model.model.loadEncoderWeights(weights); model.model.loadModelWeights(weights)
        model.model.train(false); model.model.freeze()
    }

    public func use(_ on: Bool) {
        guard on != isOn else { return }
        load(on ? adapted : base); isOn = on
    }
}
