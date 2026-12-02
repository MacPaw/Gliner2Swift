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
// UnigramTokenizer.swift
// SentencePiece Unigram tokenizer implementation for DeBERTa v3
//
// Implements the Unigram Language Model tokenization algorithm using
// Viterbi dynamic programming for optimal segmentation.
//
// Reference: https://arxiv.org/abs/1804.10959

import Foundation

// MARK: - Unigram Tokenizer

/// SentencePiece Unigram tokenizer for DeBERTa v3.
///
/// Uses Viterbi algorithm to find the globally optimal tokenization
/// that maximizes the total log-probability of the token sequence.
public final class UnigramTokenizer: @unchecked Sendable {

    // MARK: - Properties

    /// Vocabulary: token -> (id, score)
    private let vocab: [Piece: (id: Int, score: Float)]

    /// A vocabulary key compared code point by code point.
    ///
    /// Swift's `String` equality and hashing are *canonical equivalence*, which is not
    /// what a SentencePiece vocabulary means: mdeberta's has 36 pairs of pieces that are
    /// canonically equivalent but distinct (Arabic shadda + vowel in either order, Burmese
    /// and Kannada sequences), and 36 more non-NFC pieces whose NFC form is not a piece.
    /// Keyed by `String`, each pair collapsed to one id and the NFC-normalized text
    /// matched pieces the reference tokenizer can never produce.
    private struct Piece: Hashable {
        let text: String

        init(_ text: String) {
            var native = text
            native.makeContiguousUTF8()   // JSON hands out bridged strings
            self.text = native
        }

        static func == (lhs: Piece, rhs: Piece) -> Bool {
            lhs.text.utf8.elementsEqual(rhs.text.utf8)
        }

        func hash(into hasher: inout Hasher) {
            var copy = text
            copy.withUTF8 { hasher.combine(bytes: UnsafeRawBufferPointer($0)) }
        }
    }

    /// Reverse vocabulary: id -> token
    private let idToToken: [Int: String]

    /// Special tokens that should not be tokenized
    private let specialTokens: Set<String>

    /// Special token to ID mapping (for tokens from added_tokens)
    private let specialTokenToId: [String: Int]

    /// First characters of every special token.
    ///
    /// `preTokenize` used to test all ~15 special tokens with `hasPrefix` at every
    /// character of every word. One set lookup rejects the overwhelming majority of
    /// positions (in practice every special token starts with "[").
    private let specialTokenFirstChars: Set<Character>

    /// The `[UNK]` piece, and how strongly Viterbi avoids it.
    ///
    /// The checkpoint declares `unk_id: 3` and `byte_fallback: false`, so a character no
    /// piece covers is a single unknown token — NOT a run of `<0xNN>` byte pieces, which
    /// is what this tokenizer used to emit. The difference is not cosmetic: three
    /// fullwidth letters became nine byte tokens instead of one `[UNK]`, and every word
    /// position downstream shifted.
    private let unknownToken: String
    private let minimumPieceScore: Float

    /// Matches SentencePiece's unknown penalty, applied on top of the worst piece score so
    /// that any real segmentation outranks an unknown one.
    private static let unknownPenalty: Float = -10.0

    /// Length of the longest vocabulary token, in Unicode scalars (code points).
    ///
    /// Viterbi's inner loop tries every substring up to this length; the bound was
    /// hardcoded at 50 while the real maximum is far smaller, so every position paid for
    /// substrings that could not possibly be in the vocabulary.
    private let maxPieceLength: Int

    /// Collapses whitespace runs and tabs/newlines, matching the leading `Replace` stage
    /// of the normalizer Python actually runs (see `normalize` below).
    private static let whitespaceRunPattern = try? NSRegularExpression(
        pattern: "\\s{2,}|[\\n\\r\\t]", options: [])

    /// Memoized `encode` results, keyed by the exact input string.
    ///
    /// The processor encodes one token at a time, and the schema half of the prompt is
    /// byte-identical on every call with the same schema — so without memoization every
    /// entity name, field name and (long) description string is re-run through Viterbi
    /// for every text and every inference. Natural-language word frequency is Zipfian, so
    /// the text half hits often too.
    ///
    /// Guarded because Phase 5.3 parallelizes per-text preprocessing; the lock costs far
    /// less than re-running the Viterbi lattice.
    private var encodeCache: [String: [Int]] = [:]
    private let encodeCacheLock = NSLock()

    /// Upper bound on cached entries, so a long-running process cannot grow unboundedly
    /// on adversarial or highly varied input.
    private static let encodeCacheLimit = 100_000

    /// Special token IDs
    public let padTokenId: Int
    public let clsTokenId: Int
    public let sepTokenId: Int
    public let unkTokenId: Int
    public let maskTokenId: Int

    /// GLiNER2 special token IDs
    public let sepStructId: Int
    public let sepTextId: Int
    public let pTokenId: Int
    public let cTokenId: Int
    public let eTokenId: Int
    public let rTokenId: Int
    public let lTokenId: Int
    public let exampleTokenId: Int
    public let outputTokenId: Int
    public let descriptionTokenId: Int

    /// Metaspace character (word boundary marker)
    public static let metaspace: Character = "\u{2581}"  // ▁
    public static let metaspaceString = "\u{2581}"

    /// Vocabulary size
    public var vocabSize: Int { vocab.count }

    // MARK: - Initialization

    /// Initialize from tokenizer.json file
    ///
    /// - Parameter tokenizerJsonUrl: URL to tokenizer.json
    public convenience init(tokenizerJsonUrl: URL) throws {
        let data = try Data(contentsOf: tokenizerJsonUrl)
        try self.init(tokenizerJsonData: data)
    }

    /// Initialize from tokenizer.json data
    ///
    /// - Parameter tokenizerJsonData: Raw JSON data
    public init(tokenizerJsonData: Data) throws {
        // The vocabulary is 99.9 % of the file. It is read straight from the bytes
        // (`VocabularyScanner`) and only the remainder goes through `JSONSerialization`;
        // parsing the whole file into Foundation objects and walking 128k–250k two-element
        // arrays out of it was most of the tokenizer's load time — itself most of the
        // model's. Anything the scanner does not recognise falls back to the full parse.
        func parse(_ data: Data) throws -> (json: [String: Any], model: [String: Any]) {
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw TokenizerError.invalidFormat("Failed to parse tokenizer.json")
            }
            guard let model = json["model"] as? [String: Any] else {
                throw TokenizerError.invalidFormat("Missing model.vocab in tokenizer.json")
            }
            return (json, model)
        }

        var json: [String: Any]
        var model: [String: Any]
        var entries: [(piece: String, score: Float)]? = nil
        if let scanned = VocabularyScanner.scan(tokenizerJsonData),
           let stripped = try? parse(Self.removing(scanned.arrayRange, from: tokenizerJsonData)),
           // The array that was cut out must have been `model.vocab` itself: with it
           // replaced by `[]`, that is exactly what the general parser now finds there.
           (stripped.model["vocab"] as? NSArray)?.count == 0 {
            (json, model) = stripped
            entries = scanned.entries
        } else {
            (json, model) = try parse(tokenizerJsonData)
        }
        let vocabulary = try entries ?? Self.vocabularyEntries(fromParsedModel: model)

        var vocab: [Piece: (id: Int, score: Float)] = [:]
        vocab.reserveCapacity(vocabulary.count)
        var idToToken: [Int: String] = [:]
        idToToken.reserveCapacity(vocabulary.count + 32)
        var longestPiece = 1
        var lowestScore = Float.greatestFiniteMagnitude

        for (idx, entry) in vocabulary.enumerated() {
            let score = entry.score
            let piece = Piece(entry.piece)
            vocab[piece] = (id: idx, score: score)
            idToToken[idx] = piece.text
            // Scalar count, not Character count: the lattice below runs over code points,
            // and counting scalars is a plain UTF-8 scan where `count` breaks graphemes
            // (~40 ms of cold start across 128k tokens).
            longestPiece = Swift.max(longestPiece, piece.text.unicodeScalars.count)
            lowestScore = Swift.min(lowestScore, score)
        }

        // Parse added_tokens for special tokens
        var specialTokenSet: Set<String> = []
        var tokenToId: [String: Int] = [:]

        if let addedTokens = json["added_tokens"] as? [[String: Any]] {
            for token in addedTokens {
                if let content = token["content"] as? String,
                   let id = token["id"] as? Int,
                   let isSpecial = token["special"] as? Bool, isSpecial {
                    specialTokenSet.insert(content)
                    tokenToId[content] = id
                }
            }
        }

        // Add reverse mapping for special tokens (needed for idToToken lookup)
        // This matches Python's convert_ids_to_tokens which includes special tokens
        for (content, id) in tokenToId {
            idToToken[id] = content
        }

        self.vocab = vocab
        self.specialTokenFirstChars = Set(specialTokenSet.compactMap { $0.first })
        self.maxPieceLength = longestPiece
        self.minimumPieceScore = lowestScore.isFinite ? lowestScore : 0
        // `unk_id` from the model section, resolved to its piece string.
        let unkId = (model["unk_id"] as? Int) ?? 3
        self.unknownToken = idToToken[unkId] ?? "[UNK]"
        self.idToToken = idToToken
        self.specialTokens = specialTokenSet
        self.specialTokenToId = tokenToId

        // Set special token IDs (with fallbacks)
        self.padTokenId = tokenToId["[PAD]"] ?? vocab[Piece("[PAD]")]?.id ?? 0
        self.clsTokenId = tokenToId["[CLS]"] ?? vocab[Piece("[CLS]")]?.id ?? 1
        self.sepTokenId = tokenToId["[SEP]"] ?? vocab[Piece("[SEP]")]?.id ?? 2
        self.unkTokenId = tokenToId["[UNK]"] ?? vocab[Piece("[UNK]")]?.id ?? 3
        self.maskTokenId = tokenToId["[MASK]"] ?? vocab[Piece("[MASK]")]?.id ?? 128000

        // GLiNER2 special tokens
        self.sepStructId = tokenToId["[SEP_STRUCT]"] ?? vocab[Piece("[SEP_STRUCT]")]?.id ?? 128001
        self.sepTextId = tokenToId["[SEP_TEXT]"] ?? vocab[Piece("[SEP_TEXT]")]?.id ?? 128002
        self.pTokenId = tokenToId["[P]"] ?? vocab[Piece("[P]")]?.id ?? 128003
        self.cTokenId = tokenToId["[C]"] ?? vocab[Piece("[C]")]?.id ?? 128004
        self.eTokenId = tokenToId["[E]"] ?? vocab[Piece("[E]")]?.id ?? 128005
        self.rTokenId = tokenToId["[R]"] ?? vocab[Piece("[R]")]?.id ?? 128006
        self.lTokenId = tokenToId["[L]"] ?? vocab[Piece("[L]")]?.id ?? 128007
        self.exampleTokenId = tokenToId["[EXAMPLE]"] ?? vocab[Piece("[EXAMPLE]")]?.id ?? 128008
        self.outputTokenId = tokenToId["[OUTPUT]"] ?? vocab[Piece("[OUTPUT]")]?.id ?? 128009
        self.descriptionTokenId = tokenToId["[DESCRIPTION]"] ?? vocab[Piece("[DESCRIPTION]")]?.id ?? 128010
    }

    /// Apply the normalizer chain that Python's tokenizer actually runs.
    ///
    /// The parity target is `AutoTokenizer.from_pretrained(<repo>)`, which builds a fast
    /// `DebertaV2Tokenizer` whose normalizer is:
    ///
    ///     Sequence[ Replace(Regex("\s{2,}|[\n\r\t]"), " "), NFC(), Strip(right) ]
    ///
    /// Note this is NOT the chain declared in the model directory's tokenizer.json
    /// (`Strip -> Precompiled(charsmap) -> Replace`). That file is an artifact of weight
    /// conversion; transformers derives the tokenizer from `spm.model` instead and never
    /// applies the SentencePiece charsmap. The difference is observable: the charsmap maps
    /// fullwidth `Ａ` to `A` and composes decomposed accents, whereas Python's
    /// `normalizer.normalize_str("Ａ")` returns `"Ａ"` unchanged. Implementing the charsmap
    /// therefore moves Swift AWAY from Python parity — NFC is what matches.
    private func normalize(_ text: String) -> String {
        var result = text
        if let pattern = Self.whitespaceRunPattern {
            result = pattern.stringByReplacingMatches(
                in: result, options: [],
                range: NSRange(result.startIndex..., in: result),
                withTemplate: " ")
        }
        // NFC: canonical composition, e.g. "e" + U+0301 -> "é".
        result = result.precomposedStringWithCanonicalMapping
        // Strip(strip_left: false, strip_right: true)
        while let last = result.last, last.isWhitespace { result.removeLast() }
        return result
    }

    // MARK: - Vocabulary loading

    /// The vocabulary out of a fully parsed `model` object (the fallback path).
    static func vocabularyEntries(fromParsedModel model: [String: Any]) throws -> [(piece: String, score: Float)] {
        guard let vocabArray = model["vocab"] as? NSArray else {
            throw TokenizerError.invalidFormat("Missing model.vocab in tokenizer.json")
        }
        var entries: [(piece: String, score: Float)] = []
        entries.reserveCapacity(vocabArray.count)
        for index in 0..<vocabArray.count {
            // An entry's position is its token id, so a malformed entry cannot simply be
            // skipped — every id after it would shift. Score can be Int (0) or Double.
            guard let entry = vocabArray[index] as? NSArray, entry.count >= 2,
                  let token = entry[0] as? String else {
                throw TokenizerError.invalidFormat("model.vocab[\(index)] is not a [piece, score] pair")
            }
            entries.append((token, (entry[1] as? NSNumber)?.floatValue ?? 0.0))
        }
        return entries
    }

    /// `data` with the bytes in `range` (the vocabulary array) replaced by `[]`.
    private static func removing(_ range: Range<Int>, from data: Data) -> Data {
        var out = Data(capacity: data.count - range.count + 2)
        out.append(data.subdata(in: data.startIndex ..< data.startIndex + range.lowerBound))
        out.append(contentsOf: [UInt8(ascii: "["), UInt8(ascii: "]")])
        out.append(data.subdata(in: data.startIndex + range.upperBound ..< data.endIndex))
        return out
    }

    // MARK: - Tokenization

    /// Tokenize text into tokens
    ///
    /// - Parameter text: Input text
    /// - Returns: Array of token strings
    public func tokenize(_ text: String) -> [String] {
        guard !text.isEmpty else { return [] }

        // Apply the normalizer chain (whitespace collapse, NFC, right-strip) and nothing
        // else. There used to be a `trimmingCharacters(in: .whitespaces)` here, which is
        // not something the reference normalizer does — and `CharacterSet.whitespaces`
        // contains U+200B ZERO WIDTH SPACE even though `Character.isWhitespace` does not,
        // so a word consisting of a zero-width space was trimmed to nothing and vanished
        // from the token stream entirely. `normalize`'s right-strip uses the Character
        // property and has the semantics the reference tokenizer expects.
        let normalized = normalize(text)
        guard !normalized.isEmpty else { return [] }

        // Pre-tokenize: split into words (whitespace only, matches Python Metaspace)
        let words = preTokenize(normalized)

        var tokens: [String] = []
        for word in words {
            // Check if it's a special token
            if specialTokens.contains(word) {
                tokens.append(word)
                continue
            }

            // Add metaspace for word-initial tokens (except first word after special)
            let wordWithMeta = Self.metaspaceString + word

            // Tokenize using Viterbi algorithm
            let wordTokens = viterbiTokenize(wordWithMeta)
            tokens.append(contentsOf: wordTokens)
        }

        return tokens
    }

    /// Encode text into token IDs
    ///
    /// - Parameter text: Input text
    /// - Returns: Array of token IDs
    public func encode(_ text: String) -> [Int] {
        encodeCacheLock.lock()
        if let cached = encodeCache[text] {
            encodeCacheLock.unlock()
            return cached
        }
        encodeCacheLock.unlock()

        let ids = tokensToIds(tokenize(text))

        encodeCacheLock.lock()
        if encodeCache.count < Self.encodeCacheLimit {
            encodeCache[text] = ids
        }
        encodeCacheLock.unlock()
        return ids
    }

    /// Encode text with [CLS] and [SEP] tokens
    ///
    /// - Parameter text: Input text
    /// - Returns: Array of token IDs with special tokens
    public func encodeWithSpecialTokens(_ text: String) -> [Int] {
        var ids = [clsTokenId]
        ids.append(contentsOf: encode(text))
        ids.append(sepTokenId)
        return ids
    }

    /// Decode token IDs back to text
    ///
    /// - Parameter ids: Array of token IDs
    /// - Returns: Decoded text
    public func decode(_ ids: [Int]) -> String {
        let tokens = idsToTokens(ids)
        return tokensToText(tokens)
    }

    /// Convert tokens to IDs
    ///
    /// - Parameter tokens: Array of token strings
    /// - Returns: Array of token IDs
    public func tokensToIds(_ tokens: [String]) -> [Int] {
        tokens.map { token in
            // Check special tokens first (from added_tokens)
            if let specialId = specialTokenToId[token] {
                return specialId
            }
            // Then check regular vocab
            return vocab[Piece(token)]?.id ?? unkTokenId
        }
    }

    /// Convert IDs to tokens
    ///
    /// - Parameter ids: Array of token IDs
    /// - Returns: Array of token strings
    public func idsToTokens(_ ids: [Int]) -> [String] {
        ids.compactMap { id in
            idToToken[id]
        }
    }

    /// Convert token to ID
    ///
    /// - Parameter token: Token string
    /// - Returns: Token ID or nil if not found
    public func tokenToId(_ token: String) -> Int? {
        vocab[Piece(token)]?.id
    }

    /// Convert ID to token
    ///
    /// - Parameter id: Token ID
    /// - Returns: Token string or nil if not found
    public func idToToken(_ id: Int) -> String? {
        idToToken[id]
    }

    // MARK: - Pre-tokenization

    /// Split text into words while preserving special tokens.
    ///
    /// Matches Python's Metaspace pre-tokenizer behavior:
    /// - Split ONLY on whitespace (not punctuation)
    /// - Punctuation stays attached to the word
    /// - Special tokens (like [P], [E], etc.) are preserved as-is
    private func preTokenize(_ text: String) -> [String] {
        var words: [String] = []
        var currentWord = ""
        var i = text.startIndex

        while i < text.endIndex {
            // Check for special tokens at current position
            // The first-character test rejects nearly every position for the cost of one
            // set lookup, instead of ~15 `hasPrefix` calls per character.
            var foundSpecial = false
            if specialTokenFirstChars.contains(text[i]) {
                for special in specialTokens {
                    if text[i...].hasPrefix(special) {
                        // Save current word
                        if !currentWord.isEmpty {
                            words.append(currentWord)
                            currentWord = ""
                        }
                        // Add special token
                        words.append(special)
                        i = text.index(i, offsetBy: special.count)
                        foundSpecial = true
                        break
                    }
                }
            }

            if foundSpecial { continue }

            let char = text[i]

            // Split ONLY on the ASCII space, which is all the Metaspace pre-tokenizer
            // splits on: it substitutes U+2581 for " " and breaks there. Testing
            // `isWhitespace` instead also broke on NBSP, U+2009 and friends — and worse,
            // *dropped* them, where the reference tokenizer keeps them in the piece
            // stream and resolves them to [UNK]. `normalize` has already reduced every
            // run of real whitespace, and every tab/newline, to a single space.
            // Punctuation stays attached to the word.
            if char == " " {
                if !currentWord.isEmpty {
                    words.append(currentWord)
                    currentWord = ""
                }
            } else {
                // ALL other characters (including punctuation) stay with word
                currentWord.append(char)
            }

            i = text.index(after: i)
        }

        if !currentWord.isEmpty {
            words.append(currentWord)
        }

        return words
    }

    // MARK: - Viterbi Tokenization

    /// Tokenize a single word using Viterbi algorithm
    ///
    /// Finds the optimal tokenization that maximizes total log-probability.
    /// Time complexity: O(L²) where L = word length
    ///
    /// The lattice runs over Unicode scalars, as SentencePiece and the reference
    /// tokenizer do. It used to run over `Character`s (grapheme clusters): a combining
    /// mark, virama, ZWJ or variation selector fuses with its base into one `Character`,
    /// so pieces that start or end inside a cluster were unreachable and the cluster fell
    /// to `[UNK]` — most words of Thai, Hindi, Bengali, Tamil, Telugu, vowelled Arabic and
    /// pointed Hebrew, and emoji with U+FE0F, tokenized differently from Python.
    private func viterbiTokenize(_ word: String) -> [String] {
        let chars = Array(word.unicodeScalars)
        let n = chars.count

        guard n > 0 else { return [] }

        // Check if entire word is in vocabulary
        if let _ = vocab[Piece(word)] {
            return [word]
        }

        // dp[i] = best score to reach position i
        var dp = [Float](repeating: -Float.infinity, count: n + 1)
        dp[0] = 0.0

        // parent[i] = (start_pos, token) that led to position i
        var parent: [(Int, String)?] = Array(repeating: nil, count: n + 1)

        // Forward pass: find best tokenization
        for i in 0..<n {
            guard dp[i] > -Float.infinity else { continue }

            // Try all possible tokens starting at position i
            for j in (i + 1)...(min(i + maxPieceLength, n)) {
                let substring = String(String.UnicodeScalarView(chars[i..<j]))

                if let (_, score) = vocab[Piece(substring)] {
                    let newScore = dp[i] + score
                    if newScore > dp[j] {
                        dp[j] = newScore
                        parent[j] = (i, substring)
                    }
                }
            }

            // A character no piece covers becomes [UNK]. Priced below the worst real
            // piece, so it is only ever taken when nothing else reaches this position —
            // never in preference to a genuine (if unlikely) segmentation.
            let unkPosition = i + 1
            let unkScore = dp[i] + Self.unknownPenalty + minimumPieceScore
            if unkScore > dp[unkPosition] {
                dp[unkPosition] = unkScore
                parent[unkPosition] = (i, unknownToken)
            }
        }

        // Backtrack to recover tokens
        var tokens: [String] = []
        var pos = n
        while pos > 0 {
            guard let (prevPos, token) = parent[pos] else {
                // Unreachable: the [UNK] edge above connects every position to the next.
                return chars.map { String($0) }
            }
            tokens.append(token)
            pos = prevPos
        }

        // Collapse runs of [UNK] into one, matching the reference tokenizer: a word of
        // three unknown characters produces a single [UNK], not three.
        var fused: [String] = []
        fused.reserveCapacity(tokens.count)
        for token in tokens.reversed() {
            if token == unknownToken, fused.last == unknownToken { continue }
            fused.append(token)
        }
        return fused
    }

    // MARK: - Decoding

    /// Convert tokens to text
    private func tokensToText(_ tokens: [String]) -> String {
        var result = ""

        for token in tokens {
            // Skip special tokens in output
            if specialTokens.contains(token) {
                continue
            }

            // Handle control bytes
            if token.hasPrefix("<0x") && token.hasSuffix(">") {
                if let byte = parseControlByte(token) {
                    result.append(Character(UnicodeScalar(byte)))
                }
                continue
            }

            // Replace metaspace with space
            let text = token.replacingOccurrences(of: Self.metaspaceString, with: " ")
            result.append(text)
        }

        // Trim leading space (first metaspace)
        if result.hasPrefix(" ") {
            result.removeFirst()
        }

        return result
    }

    /// Parse control byte token like <0xF0>
    private func parseControlByte(_ token: String) -> UInt8? {
        guard token.hasPrefix("<0x") && token.hasSuffix(">") else {
            return nil
        }
        let hexStr = String(token.dropFirst(3).dropLast(1))
        return UInt8(hexStr, radix: 16)
    }
}

// MARK: - Errors

public enum TokenizerError: Error, LocalizedError {
    case invalidFormat(String)
    case fileNotFound(String)
    case tokenNotFound(String)

    public var errorDescription: String? {
        switch self {
        case .invalidFormat(let reason):
            return "Invalid tokenizer format: \(reason)"
        case .fileNotFound(let path):
            return "Tokenizer file not found: \(path)"
        case .tokenNotFound(let token):
            return "Token not found in vocabulary: \(token)"
        }
    }
}
