"""New-language add-on (``new_langs.json`` next to the graphs, see ``blue_onnx/new_langs.py``).

Two promises: (1) without the add-on, and for every language the add-on does not list, synthesis runs as before,
through the bundle's own text encoder and duration predictor; (2) an add-on language is read as characters by the
add-on's text encoder and duration predictor and synthesized by the bundle's own vector estimator and vocoder.
"""

import hashlib
import json
import os
import tempfile
import unicodedata
import unittest
from unittest import mock

import numpy as np

from src.blue_onnx import Style, TextToSpeech, load_text_processor
from src.blue_onnx import new_langs as nl
from src.blue_onnx.ipa_text import normalize_ipa
from src.blue_onnx.new_langs import NewLangFront, NewLangs, load_new_langs

KEEP = {" ": 3, ",": 8, ".": 10, "?": 13, "!": 4, ";": 12, ":": 11, "'": 5, "-": 9}   # the base model's ids
CHARS = sorted(set(unicodedata.normalize("NFKD", "abcdefghijklmnopqrstuvwxyzàéèçñşığöü한국") + "ािक"))
OPEN = {"fr": [255, 19, 30, 48], "tr": [255, 31, 30, 48]}
CLOSE = {"fr": [255, 200, 19, 30, 48], "tr": [255, 200, 31, 30, 48]}


NORM = '''"""A stand-in for the add-on's text rules: digits become words, quotes go, an en dash is a comma."""
def normalize(text, lang):
    for d, w in zip("0123456789", "zero one two three four five six seven eight nine".split()):
        text = text.replace(d, " " + w + " ")
    return text.replace('"', " ").replace("\u2013", ","), []
'''
G2P = '''#!/bin/sh
# a stand-in for the add-on's G2P program: one line in, one line out; refuses to run without --data (the real program
# silently falls back to built-in tables then)
[ "$2" = "--data" ] && [ -d "$3" ] || { echo "no --data" >&2; exit 3; }
read line; echo "$1:$line" | tr 'A-Z' 'a-z'
'''
NORM += '''
def ja_readings(tokens):
    return "".join(t[1] if t[1] not in (None, "*", "") else t[0] for t in tokens)
'''
BASE = {c: 20 + i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
BASE.update(KEEP)


def _md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def _bundle():
    """A bundle folder with the add-on's front-end files (no graphs)."""
    root = tempfile.mkdtemp()
    fe = os.path.join(root, "frontend", "new_langs")
    os.makedirs(fe)
    os.makedirs(os.path.join(root, "onnx"))
    os.makedirs(os.path.join(fe, "g2p_data"))
    with open(os.path.join(fe, "newlang_norm.py"), "w", encoding="utf-8") as f:
        f.write(NORM)
    with open(os.path.join(fe, "g2p"), "w", encoding="utf-8") as f:
        f.write(G2P)   # written without the executable bit, like a download
    return root


def _spec(root=None, **over):
    root = root or _bundle()
    fe = os.path.join(root, "frontend", "new_langs")
    spec = {
        "format": "blue-new-langs", "format_version": 3, "version": "test", "base_model": "bluev3-test",
        "graphs": {"text_encoder": "text_encoder_new.onnx", "duration_predictor": "duration_predictor_new.onnx"},
        "inference": {"min_latent_frames": 10},
        "languages": {
            "fr": {"frontend": "polyg2p", "open_ids": OPEN["fr"], "close_ids": CLOSE["fr"]},
            "tr": {"frontend": "chars", "open_ids": OPEN["tr"], "close_ids": CLOSE["tr"], "max_chunk_chars": 20},
        },
        "frontends": {
            "chars": {
                "normalizer": {"module": "frontend/new_langs/newlang_norm.py",
                               "files": {"frontend/new_langs/newlang_norm.py": _md5(os.path.join(fe, "newlang_norm.py"))}},
                "replace": {"\u0964": ".", "\u0965": "."}, "lowercase": True, "unicode_normalization": "NFKD",
                "drop_categories": ["Cf", "Cc", "Co", "Cn", "Cs"], "drop_chars": ["\ufffd"],
                "terminal_marks": ".!?", "append_terminal": ".", "unknown": "drop", "max_chunk_chars": 60,
                "char_to_id": {**KEEP, **{c: 256 + i for i, c in enumerate(CHARS)}},
            },
            "polyg2p": {"binary": "frontend/new_langs/g2p", "md5": _md5(os.path.join(fe, "g2p")), "max_chunk_chars": 60,
                        "data": "frontend/new_langs/g2p_data"},
        },
    }
    spec.update(over)
    spec["_root"] = root
    return spec


def _reference_chars_ids(text, lang):
    """The characters route of the training text path (newlang_text.Front.ids), verbatim, over the stand-in rules."""
    ns = {}
    exec(NORM, ns)
    new = {c: 256 + i for i, c in enumerate(CHARS)}
    t = ns["normalize"](str(text), lang)[0]
    t = " ".join(str(t).replace("\u0964", ".").replace("\u0965", ".").split())
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) not in {"Cf", "Cc", "Co", "Cn", "Cs"} and c != "\ufffd")
    t = " ".join(t.split())
    t = t if t[-1:] in ".!?" else t + "."
    out = [KEEP[c] if c in KEEP else new[c] for c in t if c in KEEP or c in new]
    return OPEN[lang] + out + CLOSE[lang]


def _reference_poly_ids(text, lang):
    """The polyg2p route: the program's line, the bundle's IPA normalization and vocabulary, unknown -> pad."""
    ipa = normalize_ipa(f"{lang}:" + " ".join(text.split()).lower(), lang=lang)
    return OPEN[lang] + [BASE.get(c, 0) for c in ipa] + CLOSE[lang]


def _reference_ids(text, lang):
    return _reference_poly_ids(text, lang) if lang == "fr" else _reference_chars_ids(text, lang)


class _Input:
    def __init__(self, name, shape=None):
        self.name = name
        self.shape = shape


class _Session:
    """Minimal stand-in for an ``ort.InferenceSession`` that records what it was fed."""

    def __init__(self, fn, inputs):
        self._fn = fn
        self._inputs = inputs
        self.feeds = []

    def get_inputs(self):
        return self._inputs

    def run(self, _outputs, feed):
        self.feeds.append(feed)
        return [self._fn(feed)]


class _BaseProcessor:
    """The bundle's tokenizer: refuses languages it does not have, as ``UnicodeProcessor`` does."""

    release = False
    _char_to_id = BASE
    pad_id = 0

    def __call__(self, text_list, lang_list, *_args):
        for lang in lang_list:
            if lang not in ("he", "en"):
                raise ValueError(f"Invalid language: {lang}")
        n = max(len(t) for t in text_list)
        ids = np.array([[1 + (ord(c) % 200) for c in t.ljust(n)] for t in text_list], dtype=np.int64)
        return ids, np.ones((len(text_list), 1, n), dtype=np.float32)


def _sessions(seconds, emb_scale):
    dp = _Session(lambda f: np.full(f["text_ids"].shape[0], seconds, np.float32), [_Input("text_ids")])
    te = _Session(lambda f: np.broadcast_to((f["text_ids"] * emb_scale).astype(np.float32)[:, None, :],
                                            (f["text_ids"].shape[0], 4, f["text_ids"].shape[1])).copy(),
                  [_Input("text_ids")])
    return dp, te


def _base_tts():
    cfgs = {"ae": {"sample_rate": 44100, "base_chunk_size": 512}, "ttl": {"chunk_compress_factor": 6, "latent_dim": 24}}
    dp, te = _sessions(1.0, 1.0)
    # the "vector estimator" mixes the text embedding into the latent, the "vocoder" returns the latent's first
    # channel: the waveform depends on the noise, on the ids and on which text encoder read them
    vf = _Session(lambda f: f["noisy_latent"] + f["text_emb"].mean(), [_Input(n) for n in ("noisy_latent", "text_emb", "style_ttl")])
    voc = _Session(lambda f: f["latent"][:, :1, :].copy(), [_Input("latent", [1, 144, "T"])])
    return TextToSpeech(cfgs, _BaseProcessor(), dp, te, vf, voc)


def _attach(tts, spec=None):
    """Attach an add-on whose two sessions are fakes (duration 2.5 s, another text encoder)."""
    spec = spec or _spec()
    addon = NewLangs(os.path.join(spec["_root"], "onnx"), spec, tts, None, None)
    addon.sessions = _sessions(2.5, -3.0)
    fake = lambda path, *_: addon.sessions[0 if "duration" in os.path.basename(path) else 1]  # noqa: E731
    with mock.patch.object(nl, "load_onnx", fake):
        addon.tts  # build now, with the fakes
    tts.new_langs = addon
    return addon


def _style(bsz=1):
    return Style(np.zeros((bsz, 2, 4), np.float32), np.zeros((bsz, 1, 3), np.float32))


class TestFront(unittest.TestCase):
    def setUp(self):
        self.spec = _spec()
        self.p = NewLangFront(self.spec, self.spec["_root"], BASE, 0)

    def test_chars_ids_equal_the_reference_rule(self):
        texts = ["Merhaba,  DÜNYA", "güneş 3 kez!", "gu\u0308nes\u0327", "  ne oldu?  ", 'o "evet" dedi \u2013 sonra', "tab\tand\nnewline",
                 "İstanbul'da", "zero\u200bwidth", "क्या\u0964", "x", ""]
        for t in texts:
            self.assertEqual(self.p.encode(t, "tr"), _reference_chars_ids(t, "tr"), t)

    def test_japanese_is_read_as_katakana(self):
        """Japanese is converted to katakana readings before the character table (the add-on was trained on kana)."""
        try:
            import fugashi  # noqa: F401
        except ImportError:
            self.skipTest("fugashi not installed (pip install fugashi unidic-lite)")
        t = self.p._normalize("東京に行きます", "ja")
        self.assertEqual(self.p._ja_kana(t), "トーキョーニイキマス")
        # acronyms by letter name and counters are the text rules' ja_readings (tested with the rules, not with this stand-in)
        with mock.patch.object(self.p, "_ja_kana", side_effect=lambda s: "KANA") as k:
            self.p.clean("東京", "ja"); self.p.clean("Merhaba", "tr")
        self.assertEqual(k.call_count, 1)

    def test_chars_outside_the_inventory_are_dropped(self):
        ids = self.p.encode("a§bж", "tr")
        self.assertEqual(ids[len(OPEN["tr"]):-len(CLOSE["tr"])], [256 + CHARS.index("a"), 256 + CHARS.index("b"), KEEP["."]])

    def test_polyg2p_route_uses_the_program_and_the_base_vocabulary(self):
        for t in ["Bonjour  le monde", "ça va?", "un, deux"]:
            self.assertEqual(self.p.encode(t, "fr"), _reference_poly_ids(t, "fr"), t)
        self.assertEqual(self.p.ipa("Un  Deux", "FR".lower()), "fr:un deux")

    def test_program_always_gets_the_data_folder(self):
        """Without --data the program drops its context models and lexicons: the stand-in fails then."""
        self.assertEqual(self.p.ipa("Un", "fr"), "fr:un")
        del self.p.poly["data"]
        with self.assertRaises(RuntimeError):
            self.p.ipa("Un", "fr")

    def test_normalizer_env_is_set_while_the_rules_are_read(self):
        self.spec["frontends"]["chars"]["normalizer"]["env"] = {"NEWLANG_TEST_FLAG": "1"}
        p = NewLangFront(self.spec, self.spec["_root"], BASE, 0)
        self.assertNotIn("NEWLANG_TEST_FLAG", os.environ)
        p._rules()
        self.assertNotIn("NEWLANG_TEST_FLAG", os.environ)      # restored after the import

    def test_front_end_files_are_checked(self):
        with open(os.path.join(self.spec["_root"], "frontend", "new_langs", "newlang_norm.py"), "a") as f:
            f.write("# edited\n")
        with self.assertRaises(RuntimeError):
            self.p.encode("merhaba", "tr")
        with open(os.path.join(self.spec["_root"], "frontend", "new_langs", "g2p"), "a") as f:
            f.write("# edited\n")
        with self.assertRaises(RuntimeError):
            self.p.encode("bonjour", "fr")

    def test_batch_is_padded_with_mask(self):
        ids, mask = self.p(["a", "abc def"], ["tr", "tr"])
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(ids.shape, (2, len(_reference_ids("abc def", "tr"))))
        n0 = len(_reference_ids("a", "tr"))
        self.assertEqual(ids[0, :n0].tolist(), _reference_ids("a", "tr"))
        self.assertTrue((ids[0, n0:] == 0).all())
        self.assertEqual(mask.shape, (2, 1, ids.shape[1]))
        self.assertEqual(mask[0, 0].tolist(), [1.0] * n0 + [0.0] * (ids.shape[1] - n0))

    def test_chunk_limit_per_language(self):
        self.assertEqual(self.p.max_chunk_chars("fr"), 60)
        self.assertEqual(self.p.max_chunk_chars("TR"), 20)


class TestLoad(unittest.TestCase):
    def _dir(self, spec, graphs=True):
        d = os.path.join(spec["_root"], "onnx") if spec is not None else tempfile.mkdtemp()
        if spec is not None:
            with open(os.path.join(d, "new_langs.json"), "w", encoding="utf-8") as f:
                json.dump(spec, f)
        if graphs:
            for name in ("text_encoder_new.onnx", "duration_predictor_new.onnx"):
                with open(os.path.join(d, name), "wb") as f:
                    f.write(b"x" * 7)
        return d

    def test_no_addon_files_is_none(self):
        self.assertIsNone(load_new_langs(self._dir(None, graphs=False), _base_tts(), None, None))

    def test_loads_and_lists_languages(self):
        addon = load_new_langs(self._dir(_spec()), _base_tts(), None, None)
        self.assertEqual(addon.langs, frozenset({"fr", "tr"}))
        self.assertIsNone(addon._tts)   # sessions are built on the first add-on language, not at load

    def test_unusable_addon_is_ignored(self):
        base = _base_tts()
        self.assertIsNone(load_new_langs(self._dir(_spec(format_version=1)), base, None, None))
        self.assertIsNone(load_new_langs(self._dir(_spec(), graphs=False), base, None, None))
        sized = _spec(files={"text_encoder_new.onnx": {"bytes": 8}})   # the file on disk has 7
        self.assertIsNone(load_new_langs(self._dir(sized), base, None, None))
        base.release = {"model": "bluev3-other"}
        self.assertIsNone(load_new_langs(self._dir(_spec()), base, None, None))
        base.release = {"model": "bluev3-test"}
        self.assertIsNotNone(load_new_langs(self._dir(_spec()), base, None, None))

    def test_language_with_an_unknown_frontend_is_left_out(self):
        spec = _spec()
        spec["languages"]["ja"] = {"frontend": "kana", "open_ids": [1], "close_ids": [2]}
        addon = load_new_langs(self._dir(spec), _base_tts(), None, None)
        self.assertEqual(addon.langs, frozenset({"fr", "tr"}))
        self.assertIsNone(addon.tts_for("ja"))


class TestRouting(unittest.TestCase):
    def test_without_addon_nothing_is_routed(self):
        tts = _base_tts()
        self.assertIsNone(tts.new_langs)
        self.assertIsNone(tts._new_lang_tts("fr"))
        with self.assertRaises(ValueError):   # as before the add-on existed
            tts("bonjour", "fr", _style(), 2, text_is_phonemes=True)

    def test_existing_language_is_bit_identical_with_the_addon(self):
        outs = []
        for with_addon in (False, True):
            tts = _base_tts()
            addon = _attach(tts) if with_addon else None
            np.random.seed(7)
            wav, dur = tts("hello there. second sentence", "en", _style(), 3, text_is_phonemes=True)
            np.random.seed(7)
            bw, bdur = tts.batch(["hello", "shalom"], ["en", "he"], _style(2), 3, text_is_phonemes=True)
            outs.append((wav, dur, bw, bdur))
            if addon:   # the add-on's graphs were never run
                self.assertEqual([len(s.feeds) for s in addon.sessions], [0, 0])
        for a, b in zip(*outs):
            np.testing.assert_array_equal(a, b)

    def test_addon_language_uses_its_own_text_graphs_and_the_shared_flow(self):
        tts = _base_tts()
        addon = _attach(tts)
        new = addon.tts
        self.assertIs(new.vector_est_ort, tts.vector_est_ort)
        self.assertIs(new.vocoder_ort, tts.vocoder_ort)
        np.random.seed(11)
        wav, dur = tts("Bonjour le monde", "fr", _style(), 4)
        self.assertEqual([len(s.feeds) for s in addon.sessions], [1, 1])
        self.assertEqual(len(tts.dp_ort.feeds) + len(tts.text_enc_ort.feeds), 0)   # the bundle's text graphs: unused
        self.assertEqual(len(tts.vector_est_ort.feeds), 4)
        self.assertEqual(len(tts.vocoder_ort.feeds), 1)
        want = _reference_ids("Bonjour le monde", "fr")
        for s in addon.sessions:
            self.assertEqual(s.feeds[0]["text_ids"][0].tolist(), want)
            self.assertEqual(s.feeds[0]["text_mask"].shape, (1, 1, len(want)))
        np.testing.assert_array_equal(dur, np.array([2.5], np.float32))
        frames = -(-int(np.float32(2.5) * 44100) // 3072)
        self.assertEqual(tts.vector_est_ort.feeds[0]["noisy_latent"].shape, (1, 144, frames))
        # same noise as a direct draw: the add-on changes the text side only
        self.assertTrue(np.array_equal(tts.vector_est_ort.feeds[0]["noisy_latent"],
                                       np.random.RandomState(11).randn(1, 144, frames).astype(np.float32)))

    def test_batch_and_stream_are_routed(self):
        tts = _base_tts()
        addon = _attach(tts)
        wav, dur = tts.batch(["merhaba", "bonjour"], ["tr", "fr"], _style(2), 2)   # both routes in one batch
        self.assertEqual(wav.shape[0], 2)
        self.assertEqual(addon.sessions[1].feeds[0]["text_ids"][1, :len(_reference_ids("bonjour", "fr"))].tolist(),
                         _reference_ids("bonjour", "fr"))
        chunks = list(tts("un. deux. trois.", "fr", _style(), 2, stream=True))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(tts.dp_ort.feeds), 0)

    def test_mixed_batch_is_refused(self):
        tts = _base_tts()
        _attach(tts)
        with self.assertRaises(ValueError):
            tts.batch(["bonjour", "hello"], ["fr", "en"], _style(2), 2)

    def test_long_text_is_cut_at_the_language_limit(self):
        tts = _base_tts()
        addon = _attach(tts)
        tts("bir iki uc dort bes, alti yedi sekiz dokuz on. on bir on iki on uc.", "tr", _style(), 1)
        feeds = addon.sessions[1].feeds
        self.assertGreater(len(feeds), 1)
        for f in feeds:   # 20 characters per chunk (+ the '.' the cleaning adds, + the tags)
            self.assertLessEqual(f["text_ids"].shape[1], 20 + 1 + len(OPEN["tr"]) + len(CLOSE["tr"]))

    def test_latent_floor(self):
        tts = _base_tts()
        addon = _attach(tts)
        addon.sessions[0]._fn = lambda f: np.full(f["text_ids"].shape[0], 0.05, np.float32)   # 1 frame of audio
        tts("a", "fr", _style(), 1)
        self.assertEqual(tts.vector_est_ort.feeds[0]["noisy_latent"].shape[2], 10)
        self.assertEqual(tts.vector_est_ort.feeds[0]["latent_mask"].sum(), 10)


class TestBundleVocabulary(unittest.TestCase):
    def test_tag_and_punctuation_ids_are_the_packaged_vocabulary(self):
        """The ids the test spec uses for tags and punctuation are the base vocabulary's."""
        v = load_text_processor()._char_to_id
        for c, i in KEEP.items():
            self.assertEqual(v[c], i, c)
        self.assertEqual([v[c] for c in "<fr>"], OPEN["fr"])
        self.assertEqual([v[c] for c in "</fr>"], CLOSE["fr"])


if __name__ == "__main__":
    unittest.main()


class TestChunkScripts(unittest.TestCase):
    """Add-on languages split at their own scripts' sentence ends; the bundle's languages keep the old rule."""

    def test_japanese_splits_at_kuten_and_joins_without_space(self):
        from src.blue_onnx import chunk_text
        from src.blue_onnx.new_langs import NewLangTTS
        t = "昨日、私は友達と一緒に東京の新しいレストランに行きました。料理はとても美味しくて、店員さんも親切でした。来週もまた行きたいと思っています。でも、予約がなかなか取れないそうです。"
        got = chunk_text(t, max_len=74, **NewLangTTS._chunk_opts(None, "ja"))
        self.assertEqual("".join(got), t)
        self.assertTrue(all(c.endswith("。") for c in got), got)

    def test_arabic_question_mark_ends_a_sentence(self):
        from src.blue_onnx import chunk_text
        from src.blue_onnx.new_langs import NewLangTTS
        got = chunk_text("هل أنت بخير؟ نعم، أنا بخير.", max_len=15, **NewLangTTS._chunk_opts(None, "ar"))
        self.assertEqual(got[0], "هل أنت بخير؟")

    def test_bundle_languages_unchanged(self):
        from src.blue_onnx import chunk_text
        t = "Hello there. 東京に行きました。This is fine? Yes, it is."
        self.assertEqual(chunk_text(t, max_len=20), chunk_text(t, max_len=20, **TextToSpeech._chunk_opts(None, "en")))


class LettersRouteTest(unittest.TestCase):
    """Letters route (cs el fi hu id nl pl pt ro sk tr uk are character languages; only fr, sv, am, ti go through the G2P program):
    the real text rules of the add-on (read through the spec, NEWLANG_EU1128=1) fold Turkish capitals (I -> dotless, dotted capital -> i)
    and write Romanian with one spelling (comma-below -> cedilla), so the runtime ids equal the training ids. Skipped without the rules file
    (env NEWLANG_TEXTRULES = the folder that holds newlang_norm.py)."""

    RULES = os.path.join(os.environ.get("NEWLANG_TEXTRULES", "/mnt/data/st3blue_1121/textrules"), "newlang_norm.py")

    def setUp(self):
        if not os.path.exists(self.RULES):
            self.skipTest("newlang_norm.py not available")
        root = _bundle()
        fe = os.path.join(root, "frontend", "new_langs")
        with open(self.RULES, encoding="utf-8") as f, open(os.path.join(fe, "newlang_norm.py"), "w", encoding="utf-8") as g:
            g.write(f.read())
        self.chars = sorted(set(unicodedata.normalize("NFKD", "abcdefghijklmnopqrstuvwxyzışţ")) | {"̧", "̆", "̈"})
        spec = _spec(root)
        spec["languages"]["ro"] = {"frontend": "chars", "open_ids": [255, 21, 31, 48], "close_ids": [255, 200, 21, 31, 48]}
        ch = spec["frontends"]["chars"]
        ch["normalizer"]["env"] = {"NEWLANG_EU1128": "1"}
        ch["normalizer"]["files"]["frontend/new_langs/newlang_norm.py"] = _md5(os.path.join(fe, "newlang_norm.py"))
        ch["char_to_id"] = {**KEEP, **{c: 256 + i for i, c in enumerate(self.chars)}}
        self.p = NewLangFront(spec, root, BASE, 0)

    def _body(self, ids, k=4, e=5):
        inv = {v: k_ for k_, v in {**KEEP, **{c: 256 + i for i, c in enumerate(self.chars)}}.items()}
        return "".join(inv[i] for i in ids[k:-e])

    def test_turkish_capitals(self):
        for t, want in [("IŞIK hızlı", "ışık hızlı."), ("İstanbul", "istanbul."), ("Işıklar", "ışıklar."), ("İZMİR", "izmir.")]:
            self.assertEqual(unicodedata.normalize("NFC", self._body(self.p.encode(t, "tr"))), want, t)

    def test_romanian_one_spelling(self):
        a = self.p.encode("Știința și țara", "ro")
        b = self.p.encode("Ştiinţa şi ţara", "ro")
        self.assertEqual(a, b)
        self.assertNotIn(256 + self.chars.index("̦"), a) if "̦" in self.chars else None
