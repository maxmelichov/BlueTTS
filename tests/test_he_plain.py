"""Plain-Hebrew add-on (``he_plain.json``, code ``hep``): its front end gives the ids of the training text path, and a
second add-on file changes nothing for Hebrew IPA, the bundle's languages or the new-language add-on's languages."""
import json
import os
import tempfile
import unittest

import numpy as np

from src.blue_onnx import new_langs as nl
from src.blue_onnx.new_langs import AddonSet, NewLangFront, NewLangs, he_plain, load_new_langs

from tests.test_new_langs import _attach, _base_tts, _md5, _spec, _style

HERE = os.path.dirname(os.path.abspath(__file__))
REF = json.load(open(os.path.join(HERE, "data", "he_plain_ref.json"), encoding="utf-8"))
OPEN_HE, CLOSE_HE = [255, 20, 18, 48], [255, 200, 20, 18, 48]   # Blue's own '<he>' / '</he>'
# the plain-Hebrew add-on's text rules for a language they do not list: hygiene only (newlang_norm.normalize)
HYGIENE = '''import unicodedata
def normalize(text, lang):
    out = []
    for ch in text:
        if ch.isspace() or unicodedata.category(ch)[0] == "Z": out.append(" ")
        elif unicodedata.category(ch)[0] != "C" and ch != "\\ufffd": out.append(ch)
    return " ".join("".join(out).split()), []
'''


def _hep_spec():
    root = tempfile.mkdtemp()
    fe = os.path.join(root, "frontend", "he_plain")
    os.makedirs(fe); os.makedirs(os.path.join(root, "onnx"))
    with open(os.path.join(fe, "newlang_norm.py"), "w", encoding="utf-8") as f:
        f.write(HYGIENE)
    return {
        "format": "blue-new-langs", "format_version": 3, "version": "test-hep", "base_model": "bluev3-test",
        "graphs": {"text_encoder": "text_encoder_hep.onnx", "duration_predictor": "duration_predictor_hep.onnx"},
        "inference": {"min_latent_frames": 10},
        "languages": {"hep": {"frontend": "he_plain", "open_ids": OPEN_HE, "close_ids": CLOSE_HE}},
        "frontends": {
            "chars": {
                "normalizer": {"module": "frontend/he_plain/newlang_norm.py",
                               "files": {"frontend/he_plain/newlang_norm.py": _md5(os.path.join(fe, "newlang_norm.py"))}},
                "replace": {"।": ".", "॥": "."}, "lowercase": True, "unicode_normalization": "NFKD",
                "drop_categories": ["Cf", "Cc", "Co", "Cn", "Cs"], "drop_chars": ["�"],
                "terminal_marks": ".!?", "append_terminal": ".", "unknown": "drop", "max_chunk_chars": 200,
                "char_to_id": REF["char_to_id"],
            },
            "he_plain": {"rule": "text_norm + he_plain, then chars"},
        },
        "_root": root,
    }


class TestHePlainFront(unittest.TestCase):
    def setUp(self):
        s = _hep_spec()
        self.p = NewLangFront(s, s["_root"], {})

    def test_ids_equal_the_training_text_path(self):
        for x in REF["items"]:
            self.assertEqual(self.p.clean(x["text"], "hep"), x["clean"], x["text"])
            self.assertEqual(self.p.encode(x["text"], "hep"), x["ids"], x["text"])

    def test_numbers_dates_prices_percent_are_words(self):
        for t, w in (("יש לי 3 ילדים.", "שלושה"), ("המחיר 25 ₪.", "שקלים"), ("הנחה של 15%.", "אחוז"),
                     ("ניפגש ב-12/03/2024.", "במרץ"), ("בשעה 08:15.", "שמונה ורבע")):
            c = self.p.clean(t, "hep")
            self.assertIn(w, c)
            self.assertFalse(any(ch.isdigit() for ch in c), c)

    def test_nikud_and_spelling(self):
        self.assertEqual(he_plain("שָׁלוֹם עֲלֵיכֶם"), "שלום עליכם")
        self.assertEqual(he_plain("לִשְׁנָתַיִי֯ם"), "לשנתיים")
        self.assertEqual(he_plain("לִשְׁנָתַיִי֯ם", keep_vowel_letters=False), "לשנתים")
        self.assertEqual(he_plain("בית־ספר"), "בית ספר")
        self.assertEqual(he_plain('צה"ל אמר "שלום"'), 'צה"ל אמר שלום')

    def test_tags_are_blue_he(self):
        ids = self.p.encode("שלום", "hep")
        self.assertEqual(ids[:4], OPEN_HE)
        self.assertEqual(ids[-5:], CLOSE_HE)


class TestTwoAddons(unittest.TestCase):
    def _dir(self, with_new=True, with_hep=True):
        new, hep = _spec(), _hep_spec()
        d = os.path.join(new["_root"], "onnx")
        if with_new:
            json.dump(new, open(os.path.join(d, "new_langs.json"), "w", encoding="utf-8"))
            for n in ("text_encoder_new.onnx", "duration_predictor_new.onnx"):
                open(os.path.join(d, n), "wb").write(b"x" * 7)
        if with_hep:   # the plain-Hebrew add-on's front-end folder sits in the same bundle
            os.rename(os.path.join(hep["_root"], "frontend", "he_plain"), os.path.join(new["_root"], "frontend", "he_plain"))
            json.dump(hep, open(os.path.join(d, "he_plain.json"), "w", encoding="utf-8"))
            for n in ("text_encoder_hep.onnx", "duration_predictor_hep.onnx"):
                open(os.path.join(d, n), "wb").write(b"y" * 7)
        return d

    def test_one_file_loads_exactly_as_before(self):
        a = load_new_langs(self._dir(with_hep=False), _base_tts(), None, None)
        self.assertIsInstance(a, NewLangs)
        self.assertEqual(a.langs, frozenset({"fr", "tr"}))
        b = load_new_langs(self._dir(with_new=False), _base_tts(), None, None)
        self.assertIsInstance(b, NewLangs)
        self.assertEqual(b.langs, frozenset({"hep"}))

    def test_routing_with_both(self):
        s = load_new_langs(self._dir(), _base_tts(), None, None)
        self.assertIsInstance(s, AddonSet)
        self.assertEqual(s.langs, frozenset({"fr", "tr", "hep"}))
        hep, new = s.addons[1], s.addons[0]
        hep._tts, new._tts = "hep-model", "new-model"           # sessions are lazy: stand-ins are enough for routing
        self.assertEqual(s.tts_for("hep"), "hep-model")
        self.assertEqual(s.tts_for(["HEP", "hep"]), "hep-model")
        self.assertEqual(s.tts_for("fr"), "new-model")
        for lang in ("he", "en", "yi", ["he", "en"]):            # Hebrew (IPA or text) and the bundle's languages: not routed
            self.assertIsNone(s.tts_for(lang))
        for mix in (["hep", "fr"], ["hep", "he"]):
            with self.assertRaises(ValueError):
                s.tts_for(mix)

    def test_bundle_languages_bit_identical_with_both_addons(self):
        outs = []
        for attach in (False, True):
            tts = _base_tts()
            if attach:
                _attach(tts)
                tts.new_langs = AddonSet([tts.new_langs, load_new_langs(self._dir(with_new=False), tts, None, None)])
            np.random.seed(7)
            wav, dur = tts("hello there. second sentence", "en", _style(), 3, text_is_phonemes=True)
            np.random.seed(7)
            bw, bd = tts.batch(["hello", "shalom"], ["en", "he"], _style(2), 3, text_is_phonemes=True)
            outs.append((wav, dur, bw, bd))
        for x, y in zip(*outs):
            np.testing.assert_array_equal(x, y)


if __name__ == "__main__":
    unittest.main()
