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
// TokenizerMultilingualParityTests.swift
// Sub-word ids of words in scripts with combining marks — Thai, Lao, Khmer, Burmese, the
// Indic scripts, vowelled Arabic, pointed Hebrew, polytonic Greek, emoji sequences —
// against the reference tokenizer, for both vocabularies the GLiNER2.5 checkpoints use.
//
// The reference segments on code points. These are the scripts where a grapheme-cluster
// lattice, or a vocabulary keyed by canonically-equivalent strings, produces `[UNK]` or a
// different split while Latin and CJK text keeps passing.
//
// Regenerate: <gliner2-ref>/.venv/bin/python scripts/generate_tokenizer_multilingual_fixtures.py

import XCTest
import Foundation
@testable import GLiNER2Swift

final class TokenizerMultilingualParityTests: XCTestCase {

    private struct Fixture: Decodable {
        struct Vocabulary: Decodable {
            let model: String
            let cases: [Case]
        }
        struct Case: Decodable {
            let script: String
            let word: String
            let ids: [Int]
        }
        let vocabularies: [String: Vocabulary]
    }

    /// Checkpoint size whose `tokenizer.json` carries each vocabulary.
    private static let checkpointSize = ["deberta-v3": "small", "mdeberta-v3": "multi"]

    func testIdsMatchPythonOnCombiningMarkScripts() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/tokenizer_multilingual.json")
        let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))

        var checked = 0
        for (name, vocabulary) in fixture.vocabularies.sorted(by: { $0.key < $1.key }) {
            guard let size = Self.checkpointSize[name],
                  let directory = TestModel.boundaryModelPath(size) else {
                print("  [skip] no checkpoint with the \(name) vocabulary")
                continue
            }
            let tokenizer = try UnigramTokenizer(
                tokenizerJsonUrl: URL(fileURLWithPath: directory).appendingPathComponent("tokenizer.json"))
            var failures: [String] = []
            var failuresByScript: [String: Int] = [:]
            for testCase in vocabulary.cases {
                let ids = tokenizer.encode(testCase.word)
                if ids != testCase.ids {
                    failuresByScript[testCase.script, default: 0] += 1
                    failures.append("\(testCase.script) '\(testCase.word)': expected \(testCase.ids), got \(ids)")
                }
            }
            checked += vocabulary.cases.count
            XCTAssertTrue(
                failures.isEmpty,
                "\(name): \(failures.count) of \(vocabulary.cases.count) words tokenize differently from Python "
                + "(\(failuresByScript.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", "))):\n  "
                + failures.prefix(8).joined(separator: "\n  "))
        }
        if checked == 0 {
            throw XCTSkip("no GLiNER2.5 checkpoint available; see TestModel.boundaryModelPath")
        }
    }
}

/// The byte-level vocabulary reader must produce exactly what the general JSON parser
/// does, for every piece and score of both shipped vocabularies.
final class VocabularyScannerTests: XCTestCase {

    func testScannerMatchesJSONSerializationOnShippedVocabularies() throws {
        var checked = 0
        for size in ["small", "multi"] {
            guard let directory = TestModel.boundaryModelPath(size) else { continue }
            let data = try Data(contentsOf: URL(fileURLWithPath: directory).appendingPathComponent("tokenizer.json"))
            let scanned = try XCTUnwrap(VocabularyScanner.scan(data), "\(size): scanner declined the file")
            let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            let model = try XCTUnwrap(json["model"] as? [String: Any])
            let reference = try UnigramTokenizer.vocabularyEntries(fromParsedModel: model)

            XCTAssertEqual(scanned.entries.count, reference.count, "\(size): entry count")
            var mismatches: [String] = []
            for (index, (fast, slow)) in zip(scanned.entries, reference).enumerated() {
                // Code-point equality: Swift `==` on String is canonical equivalence.
                if !fast.piece.unicodeScalars.elementsEqual(slow.piece.unicodeScalars) || fast.score != slow.score {
                    mismatches.append("id \(index): '\(fast.piece)' \(fast.score) vs '\(slow.piece)' \(slow.score)")
                }
            }
            XCTAssertTrue(mismatches.isEmpty,
                          "\(size): \(mismatches.count) entries differ:\n  " + mismatches.prefix(8).joined(separator: "\n  "))
            // The cut-out range is the array itself.
            let cut = data.subdata(in: scanned.arrayRange)
            XCTAssertEqual(cut.first, UInt8(ascii: "["))
            XCTAssertEqual(cut.last, UInt8(ascii: "]"))
            checked += 1
        }
        if checked == 0 { throw XCTSkip("no GLiNER2.5 checkpoint available") }
    }

    func testEscapesAndRejections() throws {
        func scan(_ text: String) -> [(piece: String, score: Float)]? {
            VocabularyScanner.scan(Data(text.utf8))?.entries
        }
        let escaped = try XCTUnwrap(scan(#"{"model":{"type":"Unigram","vocab" : [ ["a\"b\\c\/d\n\t",0], ["é▁😀", -1.5e1] , ["▁x",-3.25]]}}"#))
        XCTAssertEqual(escaped.map(\.piece), ["a\"b\\c/d\n\t", "\u{E9}\u{2581}\u{1F600}", "▁x"])
        XCTAssertEqual(escaped.map(\.score), [0, -15, -3.25])
        XCTAssertEqual(scan(#"{"model":{"vocab":[]}}"#)?.count, 0)
        // A piece that merely contains the key text is not the key.
        XCTAssertEqual(scan(#"{"added":["\"vocab\":["],"model":{"vocab":[["v",1]]}}"#)?.map(\.piece), ["v"])
        // Not the expected shape: the caller must fall back to the general parser.
        XCTAssertNil(scan(#"{"model":{"vocab":{"a":1}}}"#))
        XCTAssertNil(scan(#"{"model":{"vocab":[["a"]]}}"#))
        XCTAssertNil(scan(#"{"model":{"vocab":[["a",NaN]]}}"#))
        XCTAssertNil(scan(#"{"model":{"vocab":[["\ud83d",1]]}}"#))
        XCTAssertNil(scan(#"{"model":{"vocab":[["a",1]"#))
        XCTAssertNil(scan(#"{"model":{}}"#))
    }
}
