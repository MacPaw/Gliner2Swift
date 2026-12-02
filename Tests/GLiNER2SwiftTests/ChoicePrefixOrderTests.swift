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
// ChoicePrefixOrderTests.swift
// The classification prefix lists a structure's choice fields in declaration order, as
// Python's `_build_classification_prefix` does. It used to follow Swift dictionary
// iteration order, which is seeded per process, so a structure with two or more choice
// fields was prompted differently from one launch to the next.

import XCTest
import Foundation
@testable import GLiNER2Swift

final class ChoicePrefixOrderTests: XCTestCase {

    func testChoiceFieldsAppearInDeclarationOrder() throws {
        let directory = try TestModel.requireTokenizerDirectory()
        let processor = try SchemaTransformer.createFromLocalDirectory(directoryUrl: directory)

        // Declaration order is neither alphabetical nor reverse-alphabetical, and eight
        // fields make a chance match with a hash order vanishingly unlikely.
        let declared = ["urgent", "priority", "billable", "channel", "tier", "status", "region", "kind"]
        var builder = Schema().structure("ticket")
        for name in declared {
            builder = builder.field(name, dtype: "str", choices: ["\(name)a", "\(name)b"])
        }
        let schema = builder.done()

        let record = processor.transform(
            text: "The customer wrote in about the invoice.", schema: schema.build(), maxLen: nil)
        let prefix = record.textTokens
        let positions = declared.map { prefix.firstIndex(of: $0) }
        XCTAssertFalse(positions.contains(nil), "every choice field must appear in the prefix: \(prefix)")
        let found = positions.compactMap { $0 }
        XCTAssertEqual(found, found.sorted(),
                       "choice fields must be listed in declaration order \(declared), got prefix \(prefix)")
    }
}
