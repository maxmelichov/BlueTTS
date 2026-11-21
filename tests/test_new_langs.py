"""New-language add-on (``new_langs.json`` next to the graphs, see ``blue_onnx/new_langs.py``).

Two promises: (1) without the add-on, and for every language the add-on does not list, synthesis runs as before,
through the bundle's own text encoder and duration predictor; (2) an add-on language is read as characters by the
add-on's text encoder and duration predictor and synthesized by the bundle's own vector estimator and vocoder.
"""

import json
import os
import tempfile
import unicodedata
import unittest
from unittest import mock

import numpy as np

from src.blue_onnx import Style, TextToSpeech, load_text_processor
from src.blue_onnx import new_langs as nl
from src.blue_onnx.new_langs import CharProcessor, NewLangs, load_new_langs

KEEP = {" ": 3, ",": 8, ".": 10, "?": 13, "!": 4, ";": 12, ":": 11, "'": 5, "-": 9}   # the base model's ids
CHARS = sorted("abcdefghijklmnopqrstuvwxyzàéèçñşığöü0123456789")
OPEN = {"fr": [255, 19, 30, 48], "tr": [255, 31, 30, 48]}
CLOSE = {"fr": [255, 200, 19, 30, 48], "tr": [255, 200, 31, 30, 48]}


def _spec(**over):
    spec = {
        "format": "blue-new-langs", "format_version": 1, "version": "test", "base_model": "bluev3-test",
        "graphs": {"text_encoder": "text_encoder_new.onnx", "duration_predictor": "duration_predictor_new.onnx"},
        "default_frontend": "chars",
        "languages": {
            "fr": {"frontend": "chars", "open_ids": OPEN["fr"], "close_ids": CLOSE["fr"]},
            "tr": {"open_ids": OPEN["tr"], "close_ids": CLOSE["tr"], "max_chunk_chars": 20},   # frontend: the default
        },
        "frontends": {"chars": {
            "cleaning": {"lowercase": True, "unicode_normalization": "NFC", "strip": True, "collapse_whitespace": True,
                         "terminal_marks": ".!?", "append_terminal": "."},
            "unknown_id": 0, "min_latent_frames": 10, "max_chunk_chars": 60,
            "char_to_id": {**KEEP, **{c: 256 + i for i, c in enumerate(CHARS)}},
        }},
    }
    spec.update(over)
    return spec


def _reference_ids(text, lang):
    """The rule the add-on is trained and graded with (the PyTorch reference renderer), verbatim."""
    new = {c: 256 + i for i, c in enumerate(CHARS)}

    def clean(t):
        t = unicodedata.normalize("NFC", str(t).lower()).strip()
        t = " ".join(t.split())
        return t if t[-1:] in ".!?" else t + "."
    return OPEN[lang] + [KEEP[c] if c in KEEP else new.get(c, 0) for c in clean(text)] + CLOSE[lang]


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
    addon = NewLangs("unused", spec or _spec(), tts, None, None)
    addon.sessions = _sessions(2.5, -3.0)
    fake = lambda path, *_: addon.sessions[0 if "duration" in os.path.basename(path) else 1]  # noqa: E731
    with mock.patch.object(nl, "load_onnx", fake):
        addon.tts  # build now, with the fakes
    tts.new_langs = addon
    return addon


def _style(bsz=1):
    return Style(np.zeros((bsz, 2, 4), np.float32), np.zeros((bsz, 1, 3), np.float32))


class TestCharProcessor(unittest.TestCase):
    def setUp(self):
        self.p = CharProcessor(_spec())

    def test_ids_equal_the_reference_rule(self):
        texts = ["Bonjour,  le MONDE", "déjà vu!", "déjà vu", "  où est-ce?  ", "l'été: 25 degrés; ça va.",
                 "tab\tand\nnewline", "İstanbul'da", "x", ""]
        for lang in ("fr", "tr"):
            for t in texts:
                self.assertEqual(self.p.encode(t, lang), _reference_ids(t, lang), (lang, t))

    def test_unknown_characters_are_the_padding_id(self):
        ids = self.p.encode("a§b", "fr")
        self.assertEqual(ids[len(OPEN["fr"]):-len(CLOSE["fr"])], [256 + CHARS.index("a"), 0, 256 + CHARS.index("b"), KEEP["."]])

    def test_batch_is_padded_with_mask(self):
        ids, mask = self.p(["a", "abc def"], ["fr", "tr"])
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(ids.shape, (2, len(_reference_ids("abc def", "tr"))))
        n0 = len(_reference_ids("a", "fr"))
        self.assertEqual(ids[0, :n0].tolist(), _reference_ids("a", "fr"))
        self.assertTrue((ids[0, n0:] == 0).all())
        self.assertEqual(mask.shape, (2, 1, ids.shape[1]))
        self.assertEqual(mask[0, 0].tolist(), [1.0] * n0 + [0.0] * (ids.shape[1] - n0))

    def test_chunk_limit_per_language(self):
        self.assertEqual(self.p.max_chunk_chars("fr"), 60)
        self.assertEqual(self.p.max_chunk_chars("TR"), 20)


class TestLoad(unittest.TestCase):
    def _dir(self, spec, graphs=True):
        d = tempfile.mkdtemp()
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
        self.assertIsNone(load_new_langs(self._dir(_spec(format_version=2)), base, None, None))
        self.assertIsNone(load_new_langs(self._dir(_spec(), graphs=False), base, None, None))
        sized = _spec(files={"text_encoder_new.onnx": {"bytes": 8}})   # the file on disk has 7
        self.assertIsNone(load_new_langs(self._dir(sized), base, None, None))
        base.release = {"model": "bluev3-other"}
        self.assertIsNone(load_new_langs(self._dir(_spec()), base, None, None))
        base.release = {"model": "bluev3-test"}
        self.assertIsNotNone(load_new_langs(self._dir(_spec()), base, None, None))

    def test_language_with_an_unknown_frontend_is_left_out(self):
        spec = _spec()
        spec["languages"]["ja"] = {"frontend": "g2p", "open_ids": [1], "close_ids": [2]}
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
        wav, dur = tts.batch(["merhaba", "bonjour"], ["tr", "fr"], _style(2), 2)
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
        tts("bir iki üç dört beş, altı yedi sekiz dokuz on. on bir on iki on üç.", "tr", _style(), 1)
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
