"""Language-gated vector-field adapter (``graphs.vector_estimator`` in an add-on file; ``base_adapter.json`` for the
bundle's own languages). Promises:
  1. without the adapter files, and for every language no add-on lists (Hebrew, Yiddish), synthesis is byte-identical
     and the adapter's vector estimator never runs;
  2. an add-on language with ``graphs.vector_estimator`` uses that session, not the bundle's;
  3. a bundle language listed in ``base_adapter.json`` (front end ``bundle``) keeps the bundle's own text path
     (tokenizer, text encoder, duration predictor) and uses the adapter's vector estimator;
  4. Hebrew / Yiddish can never be listed for the adapter.
The real-graph version of promise 1 (he/yi bytes with the exported adapter installed) is tests/check_vf_adapter_bundle.py."""

import os
import unittest
from unittest import mock

import numpy as np

from src.blue_onnx import new_langs as nl
from src.blue_onnx.new_langs import NewLangs
from tests.test_new_langs import _Input, _Session, _attach, _base_tts, _sessions, _spec, _style


def _adapter_vf():
    """A stand-in adapter vector estimator: a different flow than the bundle's (adds 1.0)."""
    return _Session(lambda f: f["noisy_latent"] + f["text_emb"].mean() + 1.0, [_Input(n) for n in ("noisy_latent", "text_emb", "style_ttl")])


def _attach_with_vf(tts, spec):
    addon = NewLangs(os.path.join(spec["_root"], "onnx"), spec, tts, None, None)
    addon.sessions = _sessions(2.5, -3.0); addon.vf = _adapter_vf()

    def fake(path, *_):
        b = os.path.basename(path)
        return addon.vf if b.startswith("vector_estimator") else addon.sessions[0 if "duration" in b else 1]
    with mock.patch.object(nl, "load_onnx", fake):
        addon.tts
    return addon


def _base_spec():
    spec = _spec()
    spec.update(graphs={"vector_estimator": "vector_estimator_new.onnx"}, frontends={},
                languages={"en": {"frontend": "bundle"}})
    return spec


class TestAdapterIdentity(unittest.TestCase):
    def _render(self, tts):
        np.random.seed(7)
        a = tts("shalom shalom. second", "he", _style(), 4, text_is_phonemes=True)
        np.random.seed(7)
        b = tts.batch(["shalom", "shalom olam"], ["he", "he"], _style(2), 4, text_is_phonemes=True)
        return a + b

    def test_he_untouched_by_adapter_addons(self):
        ref = self._render(_base_tts())
        tts = _base_tts()
        add = _attach_with_vf(tts, _spec(graphs={"text_encoder": "text_encoder_new.onnx", "duration_predictor": "duration_predictor_new.onnx",
                                                 "vector_estimator": "vector_estimator_new.onnx"}))
        base = _attach_with_vf(tts, _base_spec())
        tts.new_langs = nl.AddonSet([add, base])
        got = self._render(tts)
        for x, y in zip(ref, got):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(len(add.vf.feeds) + len(base.vf.feeds), 0)    # the adapter flow never ran for Hebrew

    def test_he_yi_cannot_be_listed(self):
        spec = _base_spec(); spec["languages"] = {"en": {"frontend": "bundle"}, "he": {"frontend": "bundle"}}
        with self.assertRaises(ValueError):
            NewLangs(os.path.join(spec["_root"], "onnx"), spec, _base_tts(), None, None)

    def test_without_vector_estimator_the_bundle_flow_is_shared(self):
        tts = _base_tts(); addon = _attach(tts)
        self.assertIs(addon.tts.vector_est_ort, tts.vector_est_ort)


class TestAdapterRouting(unittest.TestCase):
    def test_new_language_uses_the_adapter_flow(self):
        tts = _base_tts()
        add = _attach_with_vf(tts, _spec(graphs={"text_encoder": "text_encoder_new.onnx", "duration_predictor": "duration_predictor_new.onnx",
                                                 "vector_estimator": "vector_estimator_new.onnx"}))
        tts.new_langs = add
        tts("Bonjour", "fr", _style(), 4)
        self.assertEqual(len(add.vf.feeds), 4); self.assertEqual(len(tts.vector_est_ort.feeds), 0)

    def test_bundle_language_keeps_its_text_path(self):
        ref_tts = _base_tts()
        np.random.seed(5); ref_tts("hello there", "en", _style(), 3, text_is_phonemes=True)
        tts = _base_tts(); base = _attach_with_vf(tts, _base_spec()); tts.new_langs = base
        self.assertTrue(base.bundle_route)
        np.random.seed(5); tts("hello there", "en", _style(), 3, text_is_phonemes=True)
        self.assertEqual(len(base.vf.feeds), 3); self.assertEqual(len(tts.vector_est_ort.feeds), 0)
        # the bundle's own text encoder and duration predictor read the bundle's ids, as without the adapter
        for got, want in ((tts.text_enc_ort.feeds, ref_tts.text_enc_ort.feeds), (tts.dp_ort.feeds, ref_tts.dp_ort.feeds)):
            self.assertEqual(len(got), len(want))
            for g, w in zip(got, want):
                np.testing.assert_array_equal(g["text_ids"], w["text_ids"])
        # the flow input at step 0 is the same noise + the same text embedding; only the flow differs
        np.testing.assert_array_equal(base.vf.feeds[0]["noisy_latent"], ref_tts.vector_est_ort.feeds[0]["noisy_latent"])
        np.testing.assert_array_equal(base.vf.feeds[0]["text_emb"], ref_tts.vector_est_ort.feeds[0]["text_emb"])



class TestInt8Name(unittest.TestCase):
    def test_adapter_graph_never_resolves_to_the_bundle_int8(self):
        import tempfile
        from src.blue_onnx.cpu import int8_vector_estimator_path
        d = tempfile.mkdtemp()
        for n in ("vector_estimator.onnx", "vector_estimator.int8.onnx", "vector_estimator_new.onnx", "vector_estimator_new.int8.onnx"):
            open(os.path.join(d, n), "wb").write(b"x")
        self.assertEqual(os.path.basename(int8_vector_estimator_path(d, os.path.join(d, "vector_estimator.onnx"))), "vector_estimator.int8.onnx")
        self.assertEqual(os.path.basename(int8_vector_estimator_path(d, os.path.join(d, "vector_estimator_new.onnx"))), "vector_estimator_new.int8.onnx")


if __name__ == "__main__":
    unittest.main()
