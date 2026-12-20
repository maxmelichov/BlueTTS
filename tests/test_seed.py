"""Reproducible synthesis: ``seed`` on BlueTTS.synthesize / stream and TextToSpeech.__call__.

The noise tests need no model. The audio tests run the BlueV3 release bundle (``BLUE_V3_BUNDLE`` or
``notmax123/BlueV3-onnx`` in the Hugging Face cache) and skip without it.
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from src.blue_onnx import BlueTTS, TextToSpeech


def _sampler():
    return SimpleNamespace(sample_rate=44100, base_chunk_size=512, chunk_compress_factor=6, ldim=24)


def _noise(seed, seconds=1.3):
    return TextToSpeech.sample_noisy_latent(_sampler(), np.array([seconds], np.float32), seed=seed)


def test_same_seed_same_noise_and_global_state_untouched():
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    a, mask_a = _noise(7)
    b, mask_b = _noise(7)
    assert np.array_equal(a, b) and np.array_equal(mask_a, mask_b)
    assert np.array_equal(np.random.get_state()[1], before)   # a local Generator, not np.random
    assert not np.array_equal(a, _noise(8)[0])
    # the reference draw: default_rng(seed).standard_normal(144 * T), shaped [1, 144, T]
    t = a.shape[-1]
    ref = np.random.default_rng(7).standard_normal(144 * t).astype(np.float32).reshape(1, 144, t)
    assert np.array_equal(a, ref * mask_a)


def test_seed_none_keeps_global_random():
    np.random.seed(5)
    a, _ = _noise(None)
    np.random.seed(5)
    b, _ = _noise(None)
    assert np.array_equal(a, b)          # still np.random.randn, as before
    assert not np.array_equal(a, _noise(None)[0])


def _bundle():
    d = os.environ.get("BLUE_V3_BUNDLE")
    if d:
        return d
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download("notmax123/BlueV3-onnx", local_files_only=True)
    except Exception:
        return None


@pytest.fixture(scope="module")
def tts():
    b = _bundle()
    if not b or not os.path.exists(os.path.join(b, "onnx", "vector_estimator.onnx")):
        pytest.skip("BlueV3 release bundle not found (set BLUE_V3_BUNDLE)")
    return BlueTTS(onnx_dir=os.path.join(b, "onnx"), style_json=os.path.join(b, "voices", "noa.json"),
                   precision="fp32")


TEXT = "התשובה הנכונה היא אפשרות בֵּית. מהירות של 2.8 מטרים בשנייה."


def test_same_seed_bit_identical_audio(tts):
    a, sr = tts.synthesize(TEXT, lang="he", seed=1234)
    b, _ = tts.synthesize(TEXT, lang="he", seed=1234)
    assert sr == tts.sample_rate and a.size > sr // 2
    assert a.dtype == np.float32 and np.array_equal(a, b)
    c, _ = tts.synthesize(TEXT, lang="he", seed=1235)
    assert not np.array_equal(a, c)


def test_seed_none_differs(tts):
    a, _ = tts.synthesize("שלום עולם", lang="he")
    b, _ = tts.synthesize("שלום עולם", lang="he")
    assert not np.array_equal(a, b)


def test_stream_matches_synthesize_with_seed(tts):
    whole, _ = tts.synthesize(TEXT, lang="he", seed=99, peak_limit=None)
    pieces = list(tts.stream(TEXT, lang="he", seed=99, peak_limit=None))
    assert len(pieces) == 2
    assert np.array_equal(np.concatenate(pieces), whole)


def test_call_seed(tts):
    kw = dict(lang="he", style=tts.style, total_step=8, seed=3)
    a, _ = tts.tts("שלום עולם", **kw)
    b, _ = tts.tts("שלום עולם", **kw)
    assert np.array_equal(a, b)
