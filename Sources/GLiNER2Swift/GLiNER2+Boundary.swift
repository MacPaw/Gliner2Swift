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
// GLiNER2+Boundary.swift
// The GLiNER2.5 (boundary architecture) decode path behind the shared public API.
//
// Matches Python: gliner2/models/boundary/engine.py:BoundaryExtractor._extract_from_batch
// followed by inference/runtime.py:format_results.

import Foundation
import MLX

/// The choice-field values of a batch, located in the classification prefix before the
/// head is read back.
///
/// A choices field is decoded by scoring each enum value at its position in the
/// classification prefix (`_decode_choice_field`). Which positions those are depends only
/// on the schema and the prompt, so every choice field of every sample is scored in the
/// head's own graph and arrives with the main readback. Scoring them on demand instead
/// re-ran the boundary encoder and blocked on the GPU once per field — and, in record
/// mode, once per field per decoded record.
struct ChoiceFieldPlan {
    typealias Present = [(choice: String, index: Int)]

    /// `[sample][queryId]`: the field's choices that occur in the prefix, in choice order.
    let present: [[Int: Present]]
    /// Widest `Present` list of the batch (the `C` axis of the scored tensor).
    let width: Int

    /// `_find_choice_idx` for every choice: exact, case-insensitive match against the
    /// prefix words; duplicates of a choice are dropped.
    static func presentChoices(_ choices: [String], prefixTokens: [String]) -> Present {
        guard !prefixTokens.isEmpty else { return [] }
        let lowered = prefixTokens.map { $0.lowercased() }
        var present: Present = []
        var seen: Set<String> = []
        for choice in choices where seen.insert(choice).inserted {
            if let index = lowered.firstIndex(of: choice.lowercased()) {
                present.append((choice, index))
            }
        }
        return present
    }

    init(layouts: [[QuerySpec]], metadata: SchemaMetadata, prefixTokens: [[String]]) {
        var present: [[Int: Present]] = []
        var width = 0
        for (i, layout) in layouts.enumerated() {
            var bySample: [Int: Present] = [:]
            for spec in layout where spec.taskType == "json_structures" {
                guard let choices = metadata.fieldMetadata[spec.fieldPath]?.choices, !choices.isEmpty else { continue }
                let found = Self.presentChoices(choices, prefixTokens: prefixTokens[i])
                guard !found.isEmpty else { continue }
                bySample[spec.queryId] = found
                width = max(width, found.count)
            }
            present.append(bySample)
        }
        self.present = present
        self.width = width
    }

    /// `[B, Q, width, 2]` int32 `(index, index + 1)` spans and their `[B, Q, width]` mask.
    func spans(batch B: Int, queries Q: Int) -> (indices: MLXArray, valid: MLXArray)? {
        guard width > 0 else { return nil }
        var indices = [Int32](repeating: 0, count: B * Q * width * 2)
        var valid = [Bool](repeating: false, count: B * Q * width)
        for (b, bySample) in present.enumerated() where b < B {
            for (q, found) in bySample where q < Q {
                for (k, item) in found.enumerated() {
                    let slot = (b * Q + q) * width + k
                    indices[2 * slot] = Int32(item.index)
                    indices[2 * slot + 1] = Int32(item.index + 1)
                    valid[slot] = true
                }
            }
        }
        return (MLXArray(indices).reshaped([B, Q, width, 2]), MLXArray(valid).reshaped([B, Q, width]))
    }
}

extension GLiNER2 {

    /// The model as a GLiNER2.5 extractor, when the loaded checkpoint is one.
    public var boundaryModel: BoundaryExtractor? { model as? BoundaryExtractor }

    /// The model as a v1 span extractor, when the loaded checkpoint is one.
    public var spanModel: SpanExtractor? { model as? SpanExtractor }

    /// The device side of one batch's boundary decode: every graph that can be built from
    /// the encoder output alone, queued for evaluation.
    struct BoundaryPrepared {
        let inputs: BoundaryBatchInputs
        /// Per sample, its classification tasks.
        let classifications: [[PendingClassification]]
        let core: BoundaryExtractor.EncodedCore?
        let output: BoundaryHead.Output?
        let choicePlan: ChoiceFieldPlan?
        let readback: BoundaryReadback.Pending?
    }

    /// Build and queue the head for a collated batch (`_extract_from_batch` up to the
    /// point where scores are read): routing tensors, the boundary head, the batch's
    /// choice-field scores and its classification probabilities. Returns immediately.
    func prepareBoundaryBatch(
        model: BoundaryExtractor,
        batch: PreprocessedBatch,
        hiddenStates: MLXArray,
        threshold: Float,
        metadata: SchemaMetadata
    ) -> BoundaryPrepared {
        let settings = model.settings
        let inputs = BoundaryBatchInputs.build(from: batch, metadata: metadata, threshold: threshold)
        let hasQueries = inputs.queryLayouts.contains { !$0.isEmpty }

        // Classification groups: the shared classifier on the [L] marker states. They
        // need nothing but the encoder output, so every task of every sample is built
        // here and evaluated with the head's readback — one synchronisation for the batch
        // rather than one per task per sample.
        var classifications: [[PendingClassification]] = []
        classifications.reserveCapacity(batch.count)
        for i in 0..<batch.count {
            var pending: [PendingClassification] = []
            let taskTypes = batch.taskTypes[i]
            let markerPositions = batch.schemaMarkerPositions[i]
            var sampleHidden: MLXArray? = nil
            for (g, schemaTokens) in batch.schemaTokensList[i].enumerated()
            where g < taskTypes.count && taskTypes[g] == "classifications" {
                guard schemaTokens.count >= 4, g < markerPositions.count,
                      !markerPositions[g].isEmpty else { continue }
                let hidden = sampleHidden ?? hiddenStates[i]
                sampleHidden = hidden
                let embs = MLX.take(hidden, MLXArray(markerPositions[g].map { Int32($0) }), axis: 0)
                let schemaName = schemaTokens[2].components(separatedBy: " [DESCRIPTION] ")[0]
                if let task = prepareClassification(
                    schemaName: schemaName, schema: batch.originalSchemas[i], embs: embs,
                    schemaTokens: schemaTokens, temperature: settings.classificationTemperature) {
                    pending.append(task)
                }
            }
            classifications.append(pending)
        }
        let classificationArrays = classifications.flatMap { $0.map(\.probabilities) }

        guard hasQueries else {
            if !classificationArrays.isEmpty { MLX.asyncEval(classificationArrays) }
            return BoundaryPrepared(inputs: inputs, classifications: classifications,
                                    core: nil, output: nil, choicePlan: nil, readback: nil)
        }

        let core = model.encodeCore(hiddenStates: hiddenStates, inputs: inputs)
        let scored = model.score(core)

        // Choice fields: score every enum value of the batch in this same graph.
        let plan = ChoiceFieldPlan(
            layouts: inputs.queryLayouts, metadata: metadata,
            prefixTokens: (0..<batch.count).map { Array(batch.textTokens[$0].prefix(inputs.wordOffsets[$0])) })
        var choicePlan: ChoiceFieldPlan? = nil
        var choiceLogits: MLXArray? = nil
        if let spans = plan.spans(batch: batch.count, queries: core.queryStates.dim(1)) {
            choicePlan = plan
            choiceLogits = model.boundaryHead.scoreExplicitSpans(
                boundary: scored.boundary, marginals: scored.marginals,
                tokenStates: core.textStates, textMask: core.textMask,
                queryStates: core.queryStates, queryMask: core.queryMask,
                indices: spans.indices, validMask: spans.valid)
        }
        let readback = BoundaryReadback.Pending(
            output: scored, settings: settings, choiceLogits: choiceLogits,
            alsoEvaluate: classificationArrays)
        readback.schedule()
        return BoundaryPrepared(inputs: inputs, classifications: classifications,
                                core: core, output: scored, choicePlan: choicePlan, readback: readback)
    }

    /// Decode one collated batch through the boundary head.
    func decodeBoundaryBatch(
        model: BoundaryExtractor,
        batch: PreprocessedBatch,
        hiddenStates: MLXArray,
        threshold: Float,
        metadata: SchemaMetadata,
        includeConfidence: Bool,
        includeSpans: Bool,
        prepared: BoundaryPrepared? = nil
    ) -> [[String: Any]] {
        guard !batch.isEmpty else { return [] }
        let settings = model.settings
        let prepared = prepared ?? prepareBoundaryBatch(
            model: model, batch: batch, hiddenStates: hiddenStates, threshold: threshold, metadata: metadata)
        let inputs = prepared.inputs
        let classifications = prepared.classifications
        let core = prepared.core
        let output = prepared.output
        let choicePlan = prepared.choicePlan
        // The one blocking synchronisation of an entity-only batch.
        let readback = prepared.readback.map { BoundaryReadback($0) }
        let decoder = BoundaryDecoder(settings: settings)

        // Relations and record groups need the readback (their pairs and candidates are
        // chosen on the host) but nothing from each other, so every sample's graphs are
        // built now and queued together; the per-sample decode below reads them as it
        // reaches them, by which time the device has usually finished.
        var relations: [PendingRelations?] = Array(repeating: nil, count: batch.count)
        var relationProposals: [(sample: Int, proposal: RelationProposal)] = []
        var recordGroups: [[RecordHead.PendingGroup]] = Array(repeating: [], count: batch.count)
        if let readback, let core {
            var queued: [MLXArray] = []
            for i in 0..<batch.count where !inputs.queryLayouts[i].isEmpty {
                let layout = inputs.queryLayouts[i]
                if settings.enableRecords, let output {
                    let specs = RecordSpecCompiler.compile(
                        layout: layout, recordMetadata: metadata.recordMetadata,
                        fieldMetadata: metadata.fieldMetadata)
                    if !specs.isEmpty {
                        let queryStates = core.queryStates[i]            // [Q, H]
                        let candidateStates = output.candidateStates[i]  // [P, H]
                        recordGroups[i] = specs.map {
                            model.recordDecoder.prepareGroup(
                                spec: $0, queryStates: queryStates, candidateStates: candidateStates,
                                readback: readback, sample: i)
                        }
                        for group in recordGroups[i] { queued.append(contentsOf: group.arrays) }
                    }
                }
                if settings.enableRelations, !metadata.relationOrder.isEmpty,
                   let proposal = proposeRelations(
                       settings: settings, readback: readback, sample: i, layout: layout, metadata: metadata,
                       wordCount: max(batch.startMappings[i].count + inputs.wordOffsets[i], 1)) {
                    relationProposals.append((i, proposal))
                }
            }
            // One scorer pass for the pairs of the whole batch.
            if let scores = scoreRelations(model: model, core: core, proposals: relationProposals) {
                queued.append(scores.probabilities)
                var cursor = 0
                for (i, proposal) in relationProposals {
                    relations[i] = PendingRelations(
                        specs: proposal.specs, pairs: proposal.pairs, scores: scores, offset: cursor)
                    cursor += proposal.pairs.count
                }
            }
            if !queued.isEmpty { MLX.asyncEval(queued) }
        }

        var results: [[String: Any]] = []
        for i in 0..<batch.count {
            var sample: [String: Any] = [:]
            let layout = inputs.queryLayouts[i]
            let offset = inputs.wordOffsets[i]
            let startMap = batch.startMappings[i]
            let endMap = batch.endMappings[i]
            let text = batch.originalTexts[i]
            let textLength = startMap.count

            if let readback, let core, !layout.isEmpty {
                let grouped = readback.groupedCandidates(
                    sample: i, queryCount: layout.count, thresholds: inputs.queryThresholds[i],
                    adaptiveThreshold: settings.adaptiveThreshold)
                let prefixTokens = Array(batch.textTokens[i].prefix(offset))

                // Record-mode structures through the instance-formation head.
                var recordNames: Set<String> = []
                if settings.enableRecords {
                    let groups = recordGroups[i]
                    recordNames = Set(groups.map(\.spec.taskName))
                    if !groups.isEmpty {
                        let records = decodeRecords(
                            model: model, core: core, readback: readback, groups: groups,
                            plannedChoices: choicePlan?.present[i] ?? [:],
                            sample: i, metadata: metadata, threshold: threshold,
                            offset: offset, textLength: textLength, text: text,
                            startMap: startMap, endMap: endMap, prefixTokens: prefixTokens,
                            includeConfidence: includeConfidence, includeSpans: includeSpans)
                        for (name, instances) in records where !instances.isEmpty { sample[name] = instances }
                    }
                }

                // Legacy structures (one instance; choice fields are scored at their
                // classification-prefix positions through the per-query reranker).
                let structures = decoder.decodeLegacyStructures(
                    layout: layout, grouped: grouped, metadata: metadata,
                    choiceDecoder: { queryId, _, choices, dtype, configured in
                        self.decodeChoiceField(
                            model: model, core: core, sample: i, queryId: queryId,
                            choices: choices, dtype: dtype, configuredThreshold: configured,
                            defaultThreshold: threshold, prefixTokens: prefixTokens,
                            includeConfidence: includeConfidence,
                            readback: readback, planned: choicePlan?.present[i][queryId])
                    },
                    skipNames: recordNames,
                    offset: offset, textLength: textLength, text: text,
                    startMap: startMap, endMap: endMap,
                    includeConfidence: includeConfidence, includeSpans: includeSpans)
                for (name, value) in structures { sample[name] = value }

                // Entities.
                if let entities = decoder.decodeEntities(
                    layout: layout, grouped: grouped,
                    nullProbabilities: { readback.nullProbability(sample: i, query: $0) },
                    metadata: metadata, offset: offset, textLength: textLength, text: text,
                    startMap: startMap, endMap: endMap,
                    includeConfidence: includeConfidence, includeSpans: includeSpans) {
                    sample["entities"] = entities
                }
            }

            // Relations: typed pairs over the entity candidates, scored by the sparse
            // relation head. Python lists every requested relation under
            // `relation_extraction`, empty when nothing matched.
            if !metadata.relationOrder.isEmpty {
                var grouped: [String: Any] = [:]
                for name in metadata.relationOrder { grouped[name] = [] as [Any] }
                if let pending = relations[i] {
                    let decoded = decodeRelations(
                        pending, metadata: metadata, threshold: threshold, offset: offset,
                        textLength: textLength, text: text, startMap: startMap, endMap: endMap,
                        includeConfidence: includeConfidence, includeSpans: includeSpans)
                    for (name, edges) in decoded { grouped[name] = edges }
                }
                sample["relation_extraction"] = grouped
            }

            // Classification results (already evaluated with the readback).
            for task in classifications[i] {
                finishClassification(task, results: &sample, includeConfidence: includeConfidence)
            }

            results.append(sample)
        }
        return results
    }

    /// One sample's relation types and the pairs proposed for them (host side).
    struct RelationProposal {
        let specs: [RelationTypeSpec]
        let pairs: [RelationPair]
        /// The sample's true word count (classification-prefix words included).
        let wordCount: Int
    }

    /// The relation probabilities of a whole batch, read back once.
    final class RelationScores {
        /// `[ΣP]` fp32 sigmoid(logit / relation temperature), in proposal order.
        let probabilities: MLXArray
        private var cached: [Float]?

        init(probabilities: MLXArray) { self.probabilities = probabilities }

        func values() -> [Float] {
            if let cached { return cached }
            let read = probabilities.asArray(Float.self)
            cached = read
            return read
        }
    }

    /// One sample's relation pairs and where their probabilities sit in the batch's scores.
    struct PendingRelations {
        let specs: [RelationTypeSpec]
        let pairs: [RelationPair]
        let scores: RelationScores
        let offset: Int
    }

    /// `_decode_relations`, host half: the sample's relation types and candidate pairs.
    /// Returns nil when the sample has no relation groups or no candidate pairs.
    func proposeRelations(
        settings: BoundaryHeadSettings, readback: BoundaryReadback,
        sample i: Int, layout: [QuerySpec], metadata: SchemaMetadata, wordCount: Int
    ) -> RelationProposal? {
        // One spec per relation group: its first two queries are the head and tail roles.
        var groups: [Int: [QuerySpec]] = [:]
        var groupOrder: [Int] = []
        for spec in layout where spec.taskType == "relations" {
            if groups[spec.taskIndex] == nil { groupOrder.append(spec.taskIndex) }
            groups[spec.taskIndex, default: []].append(spec)
        }
        var specs: [RelationTypeSpec] = []
        for g in groupOrder {
            let roles = groups[g] ?? []
            guard roles.count >= 2 else { continue }
            // A described relation is prompted as "name: description"; map it back.
            let taskName = roles[0].taskName
            let relationType = metadata.relationOrder.first { $0 == taskName || taskName.hasPrefix($0 + ": ") } ?? taskName
            specs.append(RelationTypeSpec(relationType: relationType,
                                          headQuery: roles[0].queryId, tailQuery: roles[1].queryId))
        }
        guard !specs.isEmpty else { return nil }

        let pairs = RelationPairGenerator.generate(readback: readback, sample: i, specs: specs, settings: settings)
        guard !pairs.isEmpty else { return nil }
        return RelationProposal(specs: specs, pairs: pairs, wordCount: wordCount)
    }

    /// `_decode_relations`, device half: the scoring graph for every proposed pair of the
    /// batch. Each pair is normalised by its own sample's word count, so a sample scores
    /// the same alone or in a batch.
    func scoreRelations(
        model: BoundaryExtractor, core: BoundaryExtractor.EncodedCore,
        proposals: [(sample: Int, proposal: RelationProposal)]
    ) -> RelationScores? {
        guard !proposals.isEmpty else { return nil }
        let settings = model.settings
        let Q = core.queryStates.dim(1)
        let flatQueries = core.queryStates.reshaped([core.queryStates.dim(0) * Q, core.queryStates.dim(2)])

        // Relation query state = head-role marker state ⧺ tail-role marker state.
        var headRows: [Int32] = []
        var tailRows: [Int32] = []
        var pairs: [SparseRelationScorer.SamplePair] = []
        for (i, proposal) in proposals {
            let relationOffset = headRows.count
            for spec in proposal.specs {
                headRows.append(Int32(i * Q + spec.headQuery))
                tailRows.append(Int32(i * Q + spec.tailQuery))
            }
            for pair in proposal.pairs {
                pairs.append(SparseRelationScorer.SamplePair(
                    sample: i, wordCount: proposal.wordCount, relationOffset: relationOffset, pair: pair))
            }
        }
        let heads = MLX.take(flatQueries, MLXArray(headRows), axis: 0)
        let tails = MLX.take(flatQueries, MLXArray(tailRows), axis: 0)
        let relationStates = settings.directionalRelationStates
            ? MLX.concatenated([heads, tails], axis: -1)                                 // [ΣR, 2H]
            : (heads + tails) / 2
        let logits = model.relationScorer(
            wordStates: core.textStates, relationQueryStates: relationStates, pairs: pairs)
        return RelationScores(
            probabilities: MLX.sigmoid(logits.asType(.float32) / settings.relationTemperature))
    }

    /// `_decode_relations`, second half: one readback, then thresholding and edge
    /// de-duplication.
    func decodeRelations(
        _ pending: PendingRelations, metadata: SchemaMetadata, threshold: Float,
        offset: Int, textLength: Int, text: String, startMap: [Int], endMap: [Int],
        includeConfidence: Bool, includeSpans: Bool
    ) -> [String: [Any]] {
        let specs = pending.specs
        let pairs = pending.pairs
        let all = pending.scores.values()
        guard pending.offset + pairs.count <= all.count else { return [:] }
        let probabilities = Array(all[pending.offset ..< pending.offset + pairs.count])

        let scalars = Array(text.unicodeScalars)
        func surface(_ tokenStart: Int, _ tokenEnd: Int) -> (String, Int, Int)? {
            guard tokenStart >= 0, tokenStart < tokenEnd, tokenEnd <= textLength,
                  tokenStart < startMap.count, tokenEnd - 1 < endMap.count else { return nil }
            let c0 = startMap[tokenStart], c1 = endMap[tokenEnd - 1]
            guard c0 >= 0, c1 <= scalars.count, c0 < c1 else { return nil }
            let value = String(String.UnicodeScalarView(scalars[c0..<c1])).trimmingCharacters(in: .whitespacesAndNewlines)
            return value.isEmpty ? nil : (value, c0, c1)
        }

        var edges: [String: [RelationEdgeDecoder.Edge]] = [:]
        var order: [String] = []
        for (k, pair) in pairs.enumerated() {
            let relationType = specs[pair.relationIndex].relationType
            let relationThreshold = metadata.relationMetadata[relationType]?.threshold ?? threshold
            let score = probabilities[k]
            guard score >= relationThreshold else { continue }
            guard let head = surface(pair.headStart - offset, pair.headEnd - offset),
                  let tail = surface(pair.tailStart - offset, pair.tailEnd - offset) else { continue }
            if edges[relationType] == nil { order.append(relationType) }
            edges[relationType, default: []].append(RelationEdgeDecoder.Edge(
                score: score, head: (head.0, head.1, head.2), tail: (tail.0, tail.1, tail.2)))
        }

        var out: [String: [Any]] = [:]
        for relationType in order {
            let deduped = RelationEdgeDecoder.deduplicate(edges[relationType] ?? [])
            out[relationType] = RelationEdgeDecoder.format(
                deduped, includeConfidence: includeConfidence, includeSpans: includeSpans)
        }
        return out
    }

    /// `_decode_records` for one sample: instance formation through the record head,
    /// `decode_group`, then per-field formatting with the candidate-probability gate,
    /// validators, overlap resolution and choice handling.
    func decodeRecords(
        model: BoundaryExtractor, core: BoundaryExtractor.EncodedCore, readback: BoundaryReadback,
        groups: [RecordHead.PendingGroup], plannedChoices: [Int: ChoiceFieldPlan.Present] = [:],
        sample i: Int, metadata: SchemaMetadata,
        threshold: Float, offset: Int, textLength: Int, text: String,
        startMap: [Int], endMap: [Int], prefixTokens: [String],
        includeConfidence: Bool, includeSpans: Bool
    ) -> [String: [[String: Any]]] {
        let settings = model.settings
        let recordThreshold = threshold
        let policy = settings.canonicalOverlapPolicy
        let scalars = Array(text.unicodeScalars)

        func charSpan(_ tokenStart: Int, _ tokenEnd: Int) -> (Int, Int)? {
            guard tokenStart >= 0, tokenStart < tokenEnd, tokenEnd <= textLength,
                  tokenStart < startMap.count, tokenEnd - 1 < endMap.count else { return nil }
            return (startMap[tokenStart], endMap[tokenEnd - 1])
        }
        func surface(_ cs: Int, _ ce: Int) -> String {
            guard cs >= 0, ce <= scalars.count, cs < ce else { return "" }
            return String(String.UnicodeScalarView(scalars[cs..<ce])).trimmingCharacters(in: .whitespacesAndNewlines)
        }

        typealias Formatted = (text: String, probability: Float, start: Int, end: Int)

        func formatStructureField(_ spans: [Formatted], isScalar: Bool) -> Any? {
            if !isScalar {
                return spans.map { span -> Any in
                    BoundaryDecoder.formatItem(
                        BoundaryDecoder.Item(text: span.text, confidence: span.probability, start: span.start, end: span.end),
                        includeConfidence: includeConfidence, includeSpans: includeSpans)
                }
            }
            guard let first = spans.first else { return nil }
            return BoundaryDecoder.formatItem(
                BoundaryDecoder.Item(text: first.text, confidence: first.probability, start: first.start, end: first.end),
                includeConfidence: includeConfidence, includeSpans: includeSpans)
        }

        /// `_format_field`.
        func formatField(
            spans: [(start: Int, end: Int)], fspec: RecordFieldSpec, structureName: String,
            assignmentScores: [Float]?, recordIndex: Int, recordAnchors: [(start: Int, end: Int)?]
        ) -> Any? {
            let fieldMeta = metadata.fieldMetadata["\(structureName).\(fspec.name)"]
            let isScalar = fspec.cardinality.isScalar || fieldMeta?.dtype == "str"
            let choices = fieldMeta?.choices
            var formatted: [Formatted] = []
            for (k, span) in spans.enumerated() {
                let ts = span.start - offset, te = span.end - offset
                guard ts >= 0, te <= textLength, te > ts, let (cs, ce) = charSpan(ts, te) else { continue }
                let value = surface(cs, ce)
                let candidateProbability = readback.spanProbability(sample: i, query: fspec.queryId,
                                                                    start: span.start, end: span.end)
                let assignment = (assignmentScores != nil && k < assignmentScores!.count) ? assignmentScores![k] : nil
                let probability = assignment.map { min(candidateProbability, $0) } ?? candidateProbability
                guard !value.isEmpty else { continue }
                guard !fspec.cardinality.allowsAbsent || candidateProbability >= recordThreshold else { continue }
                if let configured = fieldMeta?.threshold, probability < configured { continue }
                if let validators = fieldMeta?.validators, !validators.isEmpty,
                   !validators.allSatisfy({ $0.validate(value) }) { continue }
                formatted.append((value, probability, cs, ce))
            }
            // finalize_spans: resolve overlaps in character coordinates; scalar keeps the first.
            let resolved = OverlapResolver.resolve(
                formatted.map { ScoredSpan(score: $0.probability, start: $0.start, end: $0.end) }, policy: policy)
            var finalized: [Formatted] = []
            for span in resolved {
                if let match = formatted.first(where: { $0.start == span.start && $0.end == span.end && $0.probability == span.score }) {
                    finalized.append(match)
                }
            }
            if isScalar { finalized = Array(finalized.prefix(1)) }

            if let choices, !choices.isEmpty {
                let anchorCharSpans: [(Int, Int)?] = recordAnchors.map { anchor in
                    guard let anchor else { return nil }
                    return charSpan(anchor.start - offset, anchor.end - offset)
                }
                if recordIndex < anchorCharSpans.count, let anchorSpan = anchorCharSpans[recordIndex] {
                    let (hasLiteral, local) = Self.recordLocalChoiceMentions(
                        text: text, scalars: scalars, choices: choices, anchorCharSpans: anchorCharSpans)
                    var preferred = local[recordIndex] ?? []
                    if isScalar, !preferred.isEmpty {
                        func distance(_ m: (choice: String, start: Int, end: Int)) -> Int {
                            max(anchorSpan.0 - m.end, m.start - anchorSpan.1, 0)
                        }
                        var best = preferred[0]
                        for m in preferred.dropFirst() where distance(m) < distance(best) { best = m }
                        preferred = [best]
                    }
                    if !preferred.isEmpty {
                        return decodeChoiceField(
                            model: model, core: core, sample: i, queryId: fspec.queryId, choices: choices,
                            dtype: isScalar ? "str" : "list", configuredThreshold: fieldMeta?.threshold,
                            defaultThreshold: recordThreshold, prefixTokens: prefixTokens,
                            includeConfidence: includeConfidence, preferredChoices: preferred,
                            includeSpans: includeSpans,
                            readback: readback, planned: plannedChoices[fspec.queryId])
                    }
                    if hasLiteral { return isScalar ? nil : [] as [Any] }
                }
                var lookup: [String: String] = [:]
                for choice in choices { lookup[choice.lowercased()] = choice }
                let matched: [Formatted] = finalized.compactMap { span in
                    guard let canonical = lookup[span.text.lowercased()] else { return nil }
                    return (canonical, span.probability, span.start, span.end)
                }
                if !matched.isEmpty { return formatStructureField(matched, isScalar: isScalar) }
                return decodeChoiceField(
                    model: model, core: core, sample: i, queryId: fspec.queryId, choices: choices,
                    dtype: isScalar ? "str" : "list", configuredThreshold: fieldMeta?.threshold,
                    defaultThreshold: recordThreshold, prefixTokens: prefixTokens,
                    includeConfidence: includeConfidence, includeSpans: includeSpans,
                    readback: readback, planned: plannedChoices[fspec.queryId])
            }
            return formatStructureField(finalized, isScalar: isScalar)
        }

        var out: [String: [[String: Any]]] = [:]
        for pendingGroup in groups {
            let spec = pendingGroup.spec
            let group = pendingGroup.read()
            let decoded = RecordGroupDecoder.decode(
                group, anchorThreshold: recordThreshold, fieldThreshold: recordThreshold,
                objectThreshold: recordThreshold, temperature: settings.recordTemperature)
            let anchors = decoded.map(\.anchorSpan)
            var instances: [[String: Any]] = []
            for (recordIndex, rec) in decoded.enumerated() {
                var instance: [String: Any] = [:]
                var hasContent = false
                for fspec in spec.fields {
                    let value = formatField(
                        spans: rec.fields[fspec.queryId] ?? [], fspec: fspec, structureName: spec.taskName,
                        assignmentScores: rec.fieldScores[fspec.queryId], recordIndex: recordIndex,
                        recordAnchors: anchors)
                    if let value {
                        if let list = value as? [Any] {
                            instance[fspec.name] = BoundaryDecoder.dedupeFormatted(list)
                            if !list.isEmpty { hasContent = true }
                        } else {
                            instance[fspec.name] = value
                            hasContent = true
                        }
                    } else {
                        instance[fspec.name] = NSNull()
                    }
                }
                if hasContent { instances.append(instance) }
            }
            out[spec.taskName] = instances
        }
        return out
    }

    /// `_record_local_choice_mentions`: literal enum mentions in the text, each bound to
    /// the nearest preceding record anchor (mentions before the first anchor bind to it).
    /// Offsets are unicode-scalar positions.
    static func recordLocalChoiceMentions(
        text: String, scalars: [Unicode.Scalar], choices: [String], anchorCharSpans: [(Int, Int)?]
    ) -> (hasLiteral: Bool, byOwner: [Int: [(choice: String, start: Int, end: Int)]]) {
        var mentions: [(choice: String, start: Int, end: Int)] = []
        let nsText = text as NSString
        // NSString (UTF-16) offset → unicode-scalar offset
        var utf16ToScalar: [Int] = []
        utf16ToScalar.reserveCapacity(nsText.length + 1)
        var scalarIndex = 0
        for scalar in scalars {
            for _ in 0..<scalar.utf16.count { utf16ToScalar.append(scalarIndex) }
            scalarIndex += 1
        }
        utf16ToScalar.append(scalarIndex)
        for choice in choices {
            let pattern = "(?<!\\w)" + NSRegularExpression.escapedPattern(for: choice) + "(?!\\w)"
            guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else { continue }
            for match in regex.matches(in: text, range: NSRange(location: 0, length: nsText.length)) {
                let start = utf16ToScalar[match.range.location]
                let end = utf16ToScalar[match.range.location + match.range.length]
                mentions.append((choice, start, end))
            }
        }
        guard !mentions.isEmpty else { return (false, [:]) }
        let validAnchors = anchorCharSpans.enumerated().compactMap { index, anchor -> (index: Int, start: Int, end: Int)? in
            guard let anchor else { return nil }
            return (index, anchor.0, anchor.1)
        }.sorted { a, b in a.start != b.start ? a.start < b.start : a.index < b.index }
        guard !validAnchors.isEmpty else { return (true, [:]) }

        var assigned: [Int: [(choice: String, start: Int, end: Int)]] = [:]
        for mention in mentions.sorted(by: { $0.start < $1.start }) {
            let preceding = validAnchors.filter { $0.start <= mention.start }
            let owner: Int
            if let best = preceding.max(by: { a, b in a.start != b.start ? a.start < b.start : a.index < b.index }) {
                owner = best.index
            } else {
                owner = validAnchors[0].index
            }
            assigned[owner, default: []].append(mention)
        }
        for (owner, owned) in assigned {
            var unique: [String: (choice: String, start: Int, end: Int)] = [:]
            var order: [String] = []
            for m in owned where unique[m.choice] == nil { unique[m.choice] = m; order.append(m.choice) }
            assigned[owner] = order.compactMap { unique[$0] }.sorted { $0.start < $1.start }
        }
        return (true, assigned)
    }

    /// `_decode_choice_field`: score every enum value of a choices field at its
    /// classification-prefix position `(idx, idx+1)` through `scoreExplicitSpans`.
    ///
    /// - Returns: for `dtype == "list"` every choice with probability ≥ threshold (an empty
    ///   list when none); otherwise the best choice or nil when below threshold.
    func decodeChoiceField(
        model: BoundaryExtractor, core: BoundaryExtractor.EncodedCore,
        sample i: Int, queryId: Int, choices: [String], dtype: String,
        configuredThreshold: Float?, defaultThreshold: Float,
        prefixTokens: [String], includeConfidence: Bool,
        preferredChoices: [(choice: String, start: Int, end: Int)]? = nil,
        includeSpans: Bool = false,
        readback: BoundaryReadback? = nil,
        planned: ChoiceFieldPlan.Present? = nil
    ) -> Any? {
        // `_find_choice_idx`: exact (case-insensitive) match against the prefix words.
        let present = ChoiceFieldPlan.presentChoices(choices, prefixTokens: prefixTokens)
        guard !present.isEmpty else { return dtype == "list" ? [] as [Any] : nil }

        // Normally the scores came back with the main readback (`ChoiceFieldPlan`). The
        // on-demand pass below is the fallback for a caller whose choices are not the
        // ones the plan was built from.
        let probabilities: [Float]
        if let planned, planned.count == present.count,
           zip(planned, present).allSatisfy({ $0.choice == $1.choice && $0.index == $1.index }),
           let scored = readback?.choiceProbabilities(sample: i, query: queryId, count: present.count) {
            probabilities = scored
        } else {
            var pairs = [Int32](repeating: 0, count: present.count * 2)
            for (k, item) in present.enumerated() {
                pairs[2 * k] = Int32(item.index)
                pairs[2 * k + 1] = Int32(item.index + 1)
            }
            let indices = MLXArray(pairs).reshaped([1, 1, present.count, 2])
            let sliced = BoundaryExtractor.EncodedCore(
                textStates: core.textStates[i..<(i + 1)],
                textMask: core.textMask[i..<(i + 1)],
                queryStates: core.queryStates[i..<(i + 1), queryId..<(queryId + 1)],
                queryMask: core.queryMask[i..<(i + 1), queryId..<(queryId + 1)])
            let logits = model.scoreExplicitSpans(sliced, indices: indices)
            probabilities = MLX.sigmoid(logits.asType(.float32) / model.settings.pairTemperature)
                .reshaped([present.count]).asArray(Float.self)
        }

        // Record decoding hands over literal mentions bound to the record's anchor; they
        // are reported with their scored probability and no threshold (Python
        // `preferred_choices`).
        if let preferredChoices, !preferredChoices.isEmpty {
            var probabilityByChoice: [String: Float] = [:]
            for (k, item) in present.enumerated() { probabilityByChoice[item.choice] = probabilities[k] }
            let preferred = preferredChoices.filter { probabilityByChoice[$0.choice] != nil }
            func formatPreferred(_ item: (choice: String, start: Int, end: Int)) -> Any {
                let probability = probabilityByChoice[item.choice] ?? 0
                if includeConfidence || includeSpans {
                    var value: [String: Any] = ["text": item.choice]
                    if includeConfidence { value["confidence"] = probability }
                    if includeSpans { value["start"] = item.start; value["end"] = item.end }
                    return value
                }
                return item.choice
            }
            if dtype == "list", !preferred.isEmpty { return preferred.map(formatPreferred) }
            if let first = preferred.first { return formatPreferred(first) }
        }

        let fieldThreshold = configuredThreshold ?? defaultThreshold
        if dtype == "list" {
            var out: [Any] = []
            for (k, item) in present.enumerated() where probabilities[k] >= fieldThreshold {
                out.append(includeConfidence ? ["text": item.choice, "confidence": probabilities[k]] as [String: Any]
                                             : item.choice)
            }
            return out
        }
        var best = 0
        for k in 1..<present.count where probabilities[k] > probabilities[best] { best = k }
        guard probabilities[best] >= fieldThreshold else { return nil }
        return includeConfidence ? ["text": present[best].choice, "confidence": probabilities[best]] as [String: Any]
                                 : present[best].choice
    }
}
