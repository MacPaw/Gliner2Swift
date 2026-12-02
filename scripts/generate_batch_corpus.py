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
"""
Batch reference for the GLiNER2.5 checkpoints: what every text of a mixed-length batch
must come out as.

The prediction corpus (`generate_prediction_corpus.py`) records single-text calls only.
The Swift batch path has code of its own — padding on the word and query axes, choice
fields and relation pairs scored for the whole batch, each batch's head queued behind its
encoder — so this records, per schema, the result of every text of a 12-text set and the
Swift gate (`BoundaryBatchParityTests`) runs the set through `batchExtract`.

The expected value of a text is its **single-text** Python result. For everything but
relations Python's `batch_extract` agrees with it; for relations it does not, because the
reference normalises head/tail distance by the padded width of whatever batch the text is
in (`relations.py`), and Swift deliberately uses the text's own length. `python_batch_diffs`
counts, per schema, how many values Python itself moves by more than 1e-3 when batching.

    <gliner2-ref>/.venv/bin/python scripts/generate_batch_corpus.py --model fastino/gliner2.5-small-v1

Writes Tests/GLiNER2SwiftTests/Fixtures/prediction_corpus_boundary/<size>/batch_corpus.json.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_prediction_corpus as gpc  # noqa: E402

# Corpus cases whose texts form the batch (lengths from one word to ~150 words).
TEXT_CASES = ["ner_basic", "ner_many_labels", "ner_long_text", "ner_repeated_mention", "rel_basic",
              "rel_multi_instance", "struct_contact", "struct_multi_instance", "combined_all_tasks",
              "records_latent", "nonascii_cjk", "ner_empty_text"]
# Corpus cases whose schemas are run over the batch.
SCHEMA_CASES = ["ner_many_labels", "ner_long_text", "rel_basic", "struct_contact", "choices_basic",
                "records_natural_defaults", "records_latent", "combined_all_tasks", "cls_multi_label"]

EXTRA_TEXTS = [
    "Ticket 4821 from Maria Lopez: the invoice export is broken, this is urgent, high priority and billable. Contact by email.",
    "Low priority request from John: please update the logo when possible, not urgent, not billable. Reach him by phone.",
    "นายสมชาย ใจดี ทำงานที่บริษัท ปตท. ในกรุงเทพมหานคร",
    "राम कुमार दिल्ली में टाटा कंपनी के लिए काम करते हैं।",
]
EXTRA_SCHEMAS = [
    ("four_choice_fields", {"structures": [{"name": "ticket", "fields": [
        {"name": "requester", "dtype": "str"},
        {"name": "urgent", "dtype": "str", "choices": ["yes", "no"]},
        {"name": "priority", "dtype": "str", "choices": ["low", "medium", "high"]},
        {"name": "billable", "dtype": "str", "choices": ["yes", "no"]},
        {"name": "channel", "dtype": "str", "choices": ["email", "phone", "chat"]}]}]}),
    ("records_with_choices", {"structures": [{"name": "ticket", "mode": "natural", "fields": [
        {"name": "requester", "dtype": "str", "cardinality": "required_one", "exclusive": True},
        {"name": "priority", "dtype": "str", "choices": ["low", "medium", "high"],
         "cardinality": "required_one", "exclusive": True},
        {"name": "channel", "dtype": "list", "choices": ["email", "phone", "chat"],
         "cardinality": "zero_or_more", "exclusive": True}]}]}),
    ("two_classifications_and_relations", {
        "entities": ["person", "company", "city"],
        "relations": ["works_at", "located_in"],
        "classification": {"task": "sentiment", "labels": ["positive", "negative", "neutral"]}}),
]


def count_diffs(a, b, tolerance=1e-3):
    if isinstance(a, dict) and isinstance(b, dict):
        total = 0
        for key in set(a) | set(b):
            if key not in a or key not in b:
                total += 1
            elif key == "confidence":
                total += abs(a[key] - b[key]) > tolerance
            else:
                total += count_diffs(a[key], b[key], tolerance)
        return total
    if isinstance(a, list) and isinstance(b, list):
        return 1 if len(a) != len(b) else sum(count_diffs(x, y, tolerance) for x, y in zip(a, b))
    return int(a != b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    size = gpc.model_size_name(args.model)
    directory = gpc.default_output_dir("boundary", args.model)
    corpus = json.loads((directory / "corpus.json").read_text(encoding="utf-8"))
    by_name = {case["name"]: case for case in corpus["cases"]}
    texts = [by_name[name]["text"] for name in TEXT_CASES if name in by_name] + EXTRA_TEXTS
    schemas = [(name, {k: v for k, v in by_name[name]["schema"].items()})
               for name in SCHEMA_CASES if name in by_name] + EXTRA_SCHEMAS

    model = gpc.load_model("boundary", args.model)
    options = dict(threshold=0.5, format_results=True, include_confidence=True, include_spans=True)
    groups = []
    for name, spec in schemas:
        build_spec = {k: v for k, v in spec.items() if k != "entity_order"}
        single = [model.extract(text, gpc.build_schema(model, build_spec), **options) for text in texts]
        batch = model.batch_extract(texts, gpc.build_schema(model, build_spec),
                                    batch_size=args.batch_size, **options)
        moved = sum(count_diffs(a, b) for a, b in zip(batch, single))
        print(f"{size}/{name}: python batch vs single, values moved by > 1e-3: {moved}")
        groups.append({"name": name, "schema": spec, "threshold": 0.5,
                       "python_batch_diffs": moved, "expected": single})

    out = directory / "batch_corpus.json"
    out.write_text(json.dumps({
        "model": args.model, "generator": "scripts/generate_batch_corpus.py",
        "batch_size": args.batch_size, "texts": texts, "groups": groups,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
