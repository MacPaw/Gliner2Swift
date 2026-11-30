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
// VocabularyScanner.swift
// Reads the `model.vocab` array of a `tokenizer.json` straight from its bytes.

import Foundation

/// A single-purpose reader for the Unigram vocabulary of a HuggingFace `tokenizer.json`:
///
///     "vocab": [["<pad>", 0.0], ["▁the", -3.21], …]
///
/// The array is 128k–250k `[piece, score]` pairs and nearly the whole file. Going through
/// `JSONSerialization` builds a Foundation object for every pair, string and number and
/// then bridges each back; reading the pairs in place produces native Swift strings
/// directly and leaves a few kilobytes for the general parser.
///
/// It accepts exactly the shape above and returns nil for anything else — a missing key,
/// an entry that is not `[string, number]`, an unpaired surrogate escape — so the caller
/// can fall back to the general parser. `UnigramTokenizer` additionally checks that what
/// was cut out really was `model.vocab`.
enum VocabularyScanner {

    struct Result {
        /// The pairs, in file order: an entry's index is its token id.
        let entries: [(piece: String, score: Float)]
        /// Byte range of the array (brackets included), relative to the start of the data.
        let arrayRange: Range<Int>
    }

    static func scan(_ data: Data) -> Result? {
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Result? in
            guard let base = raw.bindMemory(to: UInt8.self).baseAddress, raw.count > 0 else { return nil }
            var cursor = Cursor(base: base, count: raw.count)
            guard let start = cursor.findVocabularyArray() else { return nil }
            guard let entries = cursor.parseArray() else { return nil }
            return Result(entries: entries, arrayRange: start ..< cursor.position)
        }
    }

    // MARK: - Byte cursor

    private struct Cursor {
        let base: UnsafePointer<UInt8>
        let count: Int
        var position = 0

        init(base: UnsafePointer<UInt8>, count: Int) {
            self.base = base
            self.count = count
        }

        private static let quote = UInt8(ascii: "\"")
        private static let backslash = UInt8(ascii: "\\")
        private static let open = UInt8(ascii: "[")
        private static let close = UInt8(ascii: "]")
        private static let comma = UInt8(ascii: ",")
        private static let colon = UInt8(ascii: ":")

        private var atEnd: Bool { position >= count }

        private mutating func skipWhitespace() {
            while position < count {
                let byte = base[position]
                guard byte == 0x20 || byte == 0x0A || byte == 0x0D || byte == 0x09 else { return }
                position += 1
            }
        }

        private mutating func expect(_ byte: UInt8) -> Bool {
            skipWhitespace()
            guard position < count, base[position] == byte else { return false }
            position += 1
            return true
        }

        /// Offset of the first `byte` at or after `from`, via `memchr` (fast in any build
        /// configuration, unlike a Swift byte loop).
        private func find(_ byte: UInt8, from: Int) -> Int? {
            guard from < count, let hit = memchr(base + from, Int32(byte), count - from) else { return nil }
            return base.distance(to: hit.assumingMemoryBound(to: UInt8.self))
        }

        /// Position the cursor on the `[` that opens the value of a `"vocab"` key and
        /// return its offset.
        mutating func findVocabularyArray() -> Int? {
            let key = Array("\"vocab\"".utf8)
            var search = 0
            while let hit = find(Self.quote, from: search) {
                search = hit + 1
                guard hit + key.count <= count,
                      memcmp(base + hit, key, key.count) == 0,
                      hit == 0 || base[hit - 1] != Self.backslash else { continue }
                position = hit + key.count
                guard expect(Self.colon) else { continue }
                skipWhitespace()
                guard position < count, base[position] == Self.open else { continue }
                return position
            }
            return nil
        }

        /// Parse `[[piece, score], …]` starting at the opening bracket; leaves the cursor
        /// just past the closing bracket.
        mutating func parseArray() -> [(piece: String, score: Float)]? {
            guard expect(Self.open) else { return nil }
            var entries: [(piece: String, score: Float)] = []
            // A pair is at least `["",0],` — a safe upper bound that avoids regrowth.
            entries.reserveCapacity(min((count - position) / 16 + 16, 1 << 20))
            skipWhitespace()
            if position < count, base[position] == Self.close {
                position += 1
                return entries
            }
            while true {
                guard expect(Self.open), expect(Self.quote), let piece = parseString(),
                      expect(Self.comma), let score = parseNumber(), expect(Self.close) else { return nil }
                entries.append((piece, score))
                skipWhitespace()
                guard position < count else { return nil }
                if base[position] == Self.comma {
                    position += 1
                } else if base[position] == Self.close {
                    position += 1
                    return entries
                } else {
                    return nil
                }
            }
        }

        /// Parse a JSON string body; the cursor is just past the opening quote and ends
        /// just past the closing one.
        private mutating func parseString() -> String? {
            let start = position
            guard var end = find(Self.quote, from: start) else { return nil }
            // No escape before the first quote: the bytes are the string.
            let firstEscape = memchr(base + start, Int32(Self.backslash), end - start)
            if firstEscape == nil {
                position = end + 1
                return String(decoding: UnsafeBufferPointer(start: base + start, count: end - start), as: UTF8.self)
            }

            var bytes: [UInt8] = []
            bytes.reserveCapacity(end - start + 8)
            var index = start
            while true {
                guard index < count else { return nil }
                let byte = base[index]
                if byte == Self.quote {
                    end = index
                    break
                }
                guard byte == Self.backslash else {
                    bytes.append(byte)
                    index += 1
                    continue
                }
                guard index + 1 < count else { return nil }
                let escape = base[index + 1]
                index += 2
                switch escape {
                case UInt8(ascii: "\""): bytes.append(0x22)
                case UInt8(ascii: "\\"): bytes.append(0x5C)
                case UInt8(ascii: "/"): bytes.append(0x2F)
                case UInt8(ascii: "b"): bytes.append(0x08)
                case UInt8(ascii: "f"): bytes.append(0x0C)
                case UInt8(ascii: "n"): bytes.append(0x0A)
                case UInt8(ascii: "r"): bytes.append(0x0D)
                case UInt8(ascii: "t"): bytes.append(0x09)
                case UInt8(ascii: "u"):
                    guard let unit = hexUnit(at: index) else { return nil }
                    index += 4
                    var value = unit
                    if (0xD800...0xDBFF).contains(unit) {
                        // A high surrogate must be followed by an escaped low one.
                        guard index + 1 < count, base[index] == Self.backslash,
                              base[index + 1] == UInt8(ascii: "u"),
                              let low = hexUnit(at: index + 2), (0xDC00...0xDFFF).contains(low) else { return nil }
                        index += 6
                        value = 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00)
                    } else if (0xDC00...0xDFFF).contains(unit) {
                        return nil
                    }
                    guard let scalar = Unicode.Scalar(value) else { return nil }
                    bytes.append(contentsOf: Array(String(scalar).utf8))
                default:
                    return nil
                }
            }
            position = end + 1
            return String(decoding: bytes, as: UTF8.self)
        }

        private func hexUnit(at index: Int) -> UInt32? {
            guard index + 4 <= count else { return nil }
            var value: UInt32 = 0
            for offset in 0..<4 {
                let byte = base[index + offset]
                let digit: UInt32
                switch byte {
                case UInt8(ascii: "0")...UInt8(ascii: "9"): digit = UInt32(byte - UInt8(ascii: "0"))
                case UInt8(ascii: "a")...UInt8(ascii: "f"): digit = UInt32(byte - UInt8(ascii: "a")) + 10
                case UInt8(ascii: "A")...UInt8(ascii: "F"): digit = UInt32(byte - UInt8(ascii: "A")) + 10
                default: return nil
                }
                value = value << 4 | digit
            }
            return value
        }

        /// Parse a JSON number up to (not including) the entry's closing bracket.
        private mutating func parseNumber() -> Float? {
            skipWhitespace()
            guard let end = find(Self.close, from: position), end > position, end - position <= 64 else { return nil }
            let text = String(decoding: UnsafeBufferPointer(start: base + position, count: end - position), as: UTF8.self)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            // JSON numbers only: `Double.init` would also take "nan", "inf" and hex floats.
            guard let first = text.utf8.first, first == UInt8(ascii: "-") || (first >= 0x30 && first <= 0x39),
                  text.utf8.allSatisfy({ ($0 >= 0x30 && $0 <= 0x39) || $0 == 0x2D || $0 == 0x2B || $0 == 0x2E || $0 == 0x65 || $0 == 0x45 }),
                  let value = Double(text) else { return nil }
            position = end
            return Float(value)
        }
    }
}
