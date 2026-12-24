#!/usr/bin/env python3
# Copyright 2026 MacPaw Way Ltd.
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
#
"""Reference logits for `GLiNER2.scoreKnownSpans` (Tests/GLiNER2SwiftTests/KnownSpansTests.swift).

Needs gliner2 2.2.0, not the 2.0.0 of requirements-gliner25.txt: 2.2 scores explicit spans
inside the shared candidate pool. CPU, fp32.

    python scripts/generate_known_span_fixtures.py
"""
import json
from pathlib import Path

import torch
from gliner2 import AutoExtractor
from gliner2.training.trainer import ExtractorCollator

MODEL = "fastino/gliner2.5-small-v1"
OUT = Path(__file__).resolve().parent.parent / "Tests/GLiNER2SwiftTests/Fixtures/known_spans_small.json"
LABELS = ["person", "company", "city", "event"]
CASES = [
    ("Tim Cook is the CEO of Apple in Cupertino.", ["Tim Cook", "Apple", "Cupertino", "CEO"]),
    ("What did Maria send after the budget review in Berlin?", ["Maria", "budget review", "Berlin"]),
    ("Satya Nadella leads Microsoft in Redmond, while Sundar Pichai runs Google in Mountain View.",
     ["Satya Nadella", "Microsoft", "Redmond", "Sundar Pichai", "Google", "Mountain View", "leads"]),
    ("Who called before the launch party?", ["launch party"]),
]


@torch.inference_mode()
def main():
    model = AutoExtractor.from_pretrained(MODEL).eval()
    model.processor.change_mode(is_training=False)
    collate = ExtractorCollator(model.processor, is_training=False, architecture=model.architecture)
    cases = []
    for text, names in CASES:
        dicts, _ = model._build_schema_dicts_and_metadata([model.create_schema().entities(LABELS)])
        batch = collate([(text, dicts[0])])
        starts, ends = batch.start_mappings[0], batch.end_mappings[0]
        chars, words = [], []
        for name in names:
            a = text.index(name)
            b = a + len(name)
            hit = [t for t in range(len(ends)) if starts[t] < b and ends[t] > a]
            chars.append([a, b])
            words.append([hit[0], hit[-1] + 1])
        core = model._encode_core(batch)
        q = core["query_states"].shape[1]
        indices = torch.tensor(words)[None, None].expand(1, q, len(words), 2)
        logits = model.boundary_head.score_explicit_spans(
            core["text_states"], core["text_mask"], core["query_states"], core["query_mask"], indices)
        fields = [spec["field_name"] for spec in core["ext_specs"][0]]
        rows = logits[0, [fields.index(label) for label in LABELS]].T.tolist()
        cases.append(dict(text=text, spans=chars, logits=[[round(v, 5) for v in row] for row in rows]))
    OUT.write_text(json.dumps(dict(model=MODEL, gliner2="2.2.0", labels=LABELS, cases=cases), indent=1) + "\n")
    print(f"{OUT}: {len(cases)} texts")


if __name__ == "__main__":
    main()
