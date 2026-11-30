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
Sub-word ids of words in scripts whose letters carry combining marks, for the two
vocabularies the GLiNER2.5 checkpoints use (DeBERTa-v3: small/base; mDeBERTa-v3: multi).

The reference tokenizer segments on code points. A grapheme-cluster lattice cannot reach
pieces that begin or end inside a cluster (a vowel sign, virama, harakat, niqqud, ZWJ or
variation selector), so these scripts are where a port goes wrong first. Every word is
tokenized exactly the way the processor does it: one `tokenizer.tokenize(word)` per word,
in both its original and lower-cased form.

    <gliner2-ref>/.venv/bin/python scripts/generate_tokenizer_multilingual_fixtures.py

Writes Tests/GLiNER2SwiftTests/Fixtures/tokenizer_multilingual.json.
"""

import json
import unicodedata
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from gliner2 import AutoExtractor  # noqa: E402

SENTENCES = {
    "thai": "นายสมชาย ใจดี ทำงานที่บริษัท ปตท. ในกรุงเทพมหานคร เมื่อวันที่ ๕ มกราคม",
    "lao": "ທ້າວ ສົມສັກ ເຮັດວຽກຢູ່ ນະຄອນຫຼວງວຽງຈັນ",
    "khmer": "លោក សុខា ធ្វើការនៅ រាជធានីភ្នំពេញ",
    "burmese": "ဦးအောင်သည် ရန်ကုန်မြို့တွင် အလုပ်လုပ်သည်",
    "hindi": "राम कुमार दिल्ली में टाटा कंपनी के लिए काम करते हैं।",
    "marathi": "सचिन तेंडुलकर मुंबईत राहतो आणि क्रिकेट खेळतो",
    "bengali": "রহিম ঢাকায় গ্রামীণফোনে কাজ করেন এবং চট্টগ্রামে থাকেন",
    "gujarati": "નરેન્દ્ર અમદાવાદમાં રિલાયન્સ કંપનીમાં કામ કરે છે",
    "punjabi": "ਗੁਰਪ੍ਰੀਤ ਸਿੰਘ ਅੰਮ੍ਰਿਤਸਰ ਵਿੱਚ ਰਹਿੰਦਾ ਹੈ",
    "tamil": "ராம் சென்னையில் டிசிஎஸ் நிறுவனத்தில் வேலை செய்கிறார்",
    "telugu": "రామ్ హైదరాబాద్‌లో ఇన్ఫోసిస్ కోసం పనిచేస్తాడు",
    "kannada": "ರವಿ ಬೆಂಗಳೂರಿನಲ್ಲಿ ವಿಪ್ರೋ ಕಂಪನಿಯಲ್ಲಿ ಕೆಲಸ ಮಾಡುತ್ತಾನೆ",
    "malayalam": "രാജു കൊച്ചിയിൽ ഇൻഫോസിസിൽ ജോലി ചെയ്യുന്നു",
    "sinhala": "සුනිල් කොළඹ නගරයේ බැංකුවක වැඩ කරයි",
    "arabic_harakat": "ذَهَبَ مُحَمَّدٌ إِلَى الْقَاهِرَةِ لِلْعَمَلِ فِي شَرِكَةِ أَرَامْكُو",
    "arabic_plain": "ذهب محمد إلى القاهرة للعمل في شركة أرامكو",
    "persian": "علی رضایی در تهران برای شرکت ایران‌خودرو کار می‌کند",
    "urdu": "احمد خان کراچی میں حبیب بینک کے لیے کام کرتے ہیں",
    "hebrew_niqqud": "דָּוִד עוֹבֵד בְּחֶבְרַת גּוּגֶל בְּתֵל אָבִיב שֶׁבְּיִשְׂרָאֵל",
    "hebrew_plain": "דוד עובד בחברת גוגל בתל אביב",
    "amharic": "አበበ በአዲስ አበባ ለኢትዮጵያ አየር መንገድ ይሠራል",
    "georgian": "გიორგი მუშაობს თბილისში საქართველოს ბანკში",
    "greek_polytonic": "Ἐν ἀρχῇ ἦν ὁ λόγος καὶ ὁ Σωκράτης ἐν Ἀθήναις",
    "vietnamese": "Nguyễn Văn An làm việc tại Hà Nội cho Tập đoàn Viettel",
    "emoji": "I ❤️ New York 👨‍👩‍👧 and 👍🏽 pizza ☺️ 🇺🇦 1️⃣ ✈️ 🏳️‍🌈",
    "latin": "Tim Cook is the CEO of Apple in Cupertino. Zoë's café résumé naïve façade",
    "cjk": "张伟在北京的阿里巴巴工作。 田中さんは東京のソニーで働いています。",
    "korean": "김민수는 서울의 삼성에서 일한다.",
    "russian": "Иван Петров работает в Яндексе в Москве. Ёлка и йод",
    "labels": "व्यक्ति शहर شَخْص مَدِينَة מָקוֹם אָדָם వ్యక్తి บุคคล บริษัท ব্যক্তি நபர்",
}

# Decomposed forms exercise NFC inside the normalizer; scripts without precomposed
# forms (Indic, Thai) are unchanged by it.
DECOMPOSED = ("latin", "vietnamese", "korean", "russian", "greek_polytonic", "cjk")

MODELS = {"deberta-v3": "fastino/gliner2.5-small-v1", "mdeberta-v3": "fastino/gliner2.5-multi-v1"}


def words():
    out = []
    for name, sentence in SENTENCES.items():
        variants = [("", sentence)]
        if name in DECOMPOSED:
            variants.append(("_nfd", unicodedata.normalize("NFD", sentence)))
        for suffix, text in variants:
            seen = set()
            for word in text.split():
                for form in (word, word.lower()):
                    if form not in seen:
                        seen.add(form)
                        out.append((name + suffix, form))
    return out


def main():
    cases = words()
    fixture = {"generator": "scripts/generate_tokenizer_multilingual_fixtures.py", "vocabularies": {}}
    for vocabulary, model_id in MODELS.items():
        tokenizer = AutoExtractor.from_pretrained(model_id).processor.tokenizer
        fixture["vocabularies"][vocabulary] = {
            "model": model_id,
            "cases": [
                {"script": script, "word": word,
                 "ids": tokenizer.convert_tokens_to_ids(tokenizer.tokenize(word))}
                for script, word in cases
            ],
        }
        print(f"{vocabulary}: {len(cases)} words")
    path = (Path(__file__).resolve().parent.parent
            / "Tests/GLiNER2SwiftTests/Fixtures/tokenizer_multilingual.json")
    path.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
