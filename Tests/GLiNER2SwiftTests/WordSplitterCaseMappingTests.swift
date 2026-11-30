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
// WordSplitterCaseMappingTests.swift
// The word splitter must match the original text and lower-case only the token values,
// like gliner2's `WhitespaceTokenSplitter`: offsets index the caller's string even where
// case mapping changes length ("İ" -> "i" + U+0307), and Greek capital sigma lower-cases
// contextually as Python's `str.lower()` does.
//
// Expected values are the output of gliner2 2.0.0's `WhitespaceTokenSplitter()(text)`.

import XCTest
@testable import GLiNER2Swift

final class WordSplitterCaseMappingTests: XCTestCase {

    private func check(_ text: String, _ expected: [(String, Int, Int)],
                       file: StaticString = #filePath, line: UInt = #line) {
        let tokens = WhitespaceTokenSplitter().tokenize(text, lower: true)
        XCTAssertEqual(tokens.map { Array($0.text.unicodeScalars) },
                       expected.map { Array($0.0.unicodeScalars) },
                       "token values for \(text)", file: file, line: line)
        XCTAssertEqual(tokens.map(\.start), expected.map(\.1), "starts for \(text)", file: file, line: line)
        XCTAssertEqual(tokens.map(\.end), expected.map(\.2), "ends for \(text)", file: file, line: line)
    }

    func testDottedCapitalIKeepsOffsetsAndStaysOneWord() {
        check("\u{0130}stanbul is where Ahmet lives.", [
            ("i\u{0307}stanbul", 0, 8), ("is", 9, 11), ("where", 12, 17),
            ("ahmet", 18, 23), ("lives", 24, 29), (".", 29, 30),
        ])
        check("D\u{0130}YARBAKIR'da \u{0130}\u{015E} BANKASI", [
            ("di\u{0307}yarbakir", 0, 10), ("'", 10, 11), ("da", 11, 13),
            ("i\u{0307}\u{015F}", 14, 16), ("bankasi", 17, 24),
        ])
    }

    func testGreekFinalSigma() {
        check("\u{039F}\u{0394}\u{039F}\u{03A3} \u{0391}\u{0398}\u{0397}\u{039D}\u{0391}\u{03A3} 12, \u{0391}\u{0398}\u{0397}\u{039D}\u{0391}", [
            ("\u{03BF}\u{03B4}\u{03BF}\u{03C2}", 0, 4), ("\u{03B1}\u{03B8}\u{03B7}\u{03BD}\u{03B1}\u{03C2}", 5, 11),
            ("12", 12, 14), (",", 14, 15), ("\u{03B1}\u{03B8}\u{03B7}\u{03BD}\u{03B1}", 16, 21),
        ])
        // A lone sigma is not final; a doubled one ends in a final sigma.
        check("\u{03A3} \u{03A3}\u{03A3} \u{0391}\u{03A3}. \u{03A3}\u{03AF}\u{03C3}\u{03C5}\u{03C6}\u{03BF}\u{03C2} \u{038C}\u{03A3}\u{039F}\u{03A3}", [
            ("\u{03C3}", 0, 1), ("\u{03C3}\u{03C2}", 2, 4), ("\u{03B1}\u{03C2}", 5, 7), (".", 7, 8),
            ("\u{03C3}\u{03AF}\u{03C3}\u{03C5}\u{03C6}\u{03BF}\u{03C2}", 9, 16), ("\u{03CC}\u{03C3}\u{03BF}\u{03C2}", 17, 21),
        ])
    }

    func testOrdinaryCaseMappingIsUnchanged() {
        check("Stra\u{00DF}e GROSS \u{1E9E} \u{01C5}", [
            ("stra\u{00DF}e", 0, 6), ("gross", 7, 12), ("\u{00DF}", 13, 14), ("\u{01C6}", 15, 16),
        ])
        check("Tim Cook visited Z\u{00FC}rich on 3-Mar-2024: see https://Example.com/A?b=C or mail Tim.Cook@Apple.COM @TimCook", [
            ("tim", 0, 3), ("cook", 4, 8), ("visited", 9, 16), ("z\u{00FC}rich", 17, 23), ("on", 24, 26),
            ("3-mar-2024", 27, 37), (":", 37, 38), ("see", 39, 42), ("https://example.com/a?b=c", 43, 68),
            ("or", 69, 71), ("mail", 72, 76), ("tim.cook@apple.com", 77, 95), ("@timcook", 96, 104),
        ])
    }
}
