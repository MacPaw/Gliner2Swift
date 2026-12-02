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
// WhitespaceTokenSplitter.swift
// Fast regex-based tokenizer for text splitting
//
// Matches Python: gliner2/processor.py:WhitespaceTokenSplitter

import Foundation

/// Token with its character span in original text
public struct Token: Sendable, Equatable {
    /// The token text
    public let text: String
    /// Start character index in original text
    public let start: Int
    /// End character index in original text (exclusive)
    public let end: Int
}

/// Fast regex-based tokenizer for text splitting.
///
/// Handles:
/// - URLs (http://, https://, www.)
/// - Email addresses
/// - Twitter/social handles (@username)
/// - Words with internal hyphens/underscores
/// - Single non-whitespace characters
public struct WhitespaceTokenSplitter: Sendable {
    /// Regex pattern for tokenization
    ///
    /// Matches (in order of priority):
    /// 1. URLs: https?://... or www....
    /// 2. Emails: word@domain.tld
    /// 3. Handles: @username
    /// 4. Words: word-word_word
    /// 5. Single characters: any non-whitespace
    private static let pattern: NSRegularExpression = {
        // `\w` is spelled out rather than used directly. ICU defines it to include
        // `\p{M}` (combining marks), Python's `re` does not — it is alphanumerics per
        // `str.isalnum()` plus underscore. On decomposed text that one difference splits
        // words differently: "montre" + U+0301 + "al" is one word to ICU and three to
        // Python, which shifts every character offset after the first accent. The class
        // below is Python's definition; for ASCII it is identical to `\w`.
        let word = "[\\p{L}\\p{Nl}\\p{No}\\p{Nd}_]"
        let patternString = """
        (?:https?://[^\\s]+|www\\.[^\\s]+)\
        |[a-z0-9._%+-]+@[a-z0-9.-]+\\.[a-z]{2,}\
        |@[a-z0-9_]+\
        |\(word)+(?:[-_]\(word)+)*\
        |\\S
        """
        return try! NSRegularExpression(
            pattern: patternString,
            options: [.caseInsensitive, .allowCommentsAndWhitespace]
        )
    }()

    public init() {}

    /// Tokenize text into tokens with character spans
    ///
    /// - Parameters:
    ///   - text: Input text to tokenize
    ///   - lower: Whether to lowercase the text (default: true)
    /// - Returns: Array of tokens with their spans
    public func tokenize(_ text: String, lower: Bool = true) -> [Token] {
        // Match against the ORIGINAL text (the pattern is case-insensitive) and lower-case
        // only the token values, as the reference splitter does. Lower-casing the text
        // first corrupts offsets wherever case mapping changes length: "İ" (U+0130)
        // becomes "i" + U+0307, which shifted every later offset by one per "İ" and split
        // the word at the combining dot.
        let processedText = text

        let range = NSRange(processedText.startIndex..., in: processedText)
        let matches = Self.pattern.matches(in: processedText, options: [], range: range)

        // Offsets are counted in UNICODE SCALARS, not Swift Characters. Python reports
        // character offsets in codepoints, so a grapheme-cluster count diverges on any
        // multi-scalar cluster -- decomposed accents ("e" + U+0301) being the common case,
        // where Swift sees 1 Character and Python sees 2 characters.
        //
        // Matches arrive in document order, so a running cursor gives the whole pass
        // linear cost; `distance(from: startIndex,...)` per match would be quadratic in
        // the text length.
        let scalars = processedText.unicodeScalars
        var cursorIndex = scalars.startIndex
        var cursorOffset = 0

        var tokens: [Token] = []
        tokens.reserveCapacity(matches.count)

        for match in matches {
            guard let swiftRange = Range(match.range, in: processedText) else { continue }

            let start = cursorOffset + scalars.distance(from: cursorIndex, to: swiftRange.lowerBound)
            let end = start + scalars.distance(from: swiftRange.lowerBound, to: swiftRange.upperBound)
            cursorIndex = swiftRange.upperBound
            cursorOffset = end

            let value = String(processedText[swiftRange])
            tokens.append(Token(text: lower ? Self.lowercased(value) : value, start: start, end: end))
        }
        return tokens
    }

    /// Python's `str.lower()` for one token.
    ///
    /// `String.lowercased()` is the same full case mapping except for Greek capital sigma,
    /// which Python maps contextually: `ς` at the end of a word (preceded by a cased
    /// letter and not followed by one, skipping case-ignorable characters), `σ`
    /// elsewhere. Swift always produces `σ`, so "ΟΔΟΣ" came out as "οδοσ", not "οδος".
    static func lowercased(_ token: String) -> String {
        let capitalSigma: Unicode.Scalar = "\u{03A3}"
        guard token.unicodeScalars.contains(capitalSigma) else { return token.lowercased() }

        let scalars = Array(token.unicodeScalars)
        var result = String.UnicodeScalarView()
        for (index, scalar) in scalars.enumerated() {
            guard scalar == capitalSigma else {
                result.append(contentsOf: scalar.properties.lowercaseMapping.unicodeScalars)
                continue
            }
            var before = index - 1
            while before >= 0, scalars[before].properties.isCaseIgnorable { before -= 1 }
            var isFinal = before >= 0 && scalars[before].properties.isCased
            if isFinal {
                var after = index + 1
                while after < scalars.count, scalars[after].properties.isCaseIgnorable { after += 1 }
                isFinal = after == scalars.count || !scalars[after].properties.isCased
            }
            result.append(isFinal ? "\u{03C2}" : "\u{03C3}")
        }
        return String(result)
    }

    /// Tokenize and return only token strings
    ///
    /// - Parameters:
    ///   - text: Input text to tokenize
    ///   - lower: Whether to lowercase the text (default: true)
    /// - Returns: Array of token strings
    public func tokenizeText(_ text: String, lower: Bool = true) -> [String] {
        tokenize(text, lower: lower).map { $0.text }
    }
}

// MARK: - Convenience Extensions

extension Array where Element == Token {
    /// Get start character indices
    public var starts: [Int] {
        map { $0.start }
    }

    /// Get end character indices
    public var ends: [Int] {
        map { $0.end }
    }

    /// Get token texts
    public var texts: [String] {
        map { $0.text }
    }
}
