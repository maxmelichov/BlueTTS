"""blue-onnx against the BlueV3 text-handling contract (tests/golden/cases.jsonl, vendored from BlueV3).

The release-bundle path (``TextProcessor(release=...)``: ``plan`` -> chunks -> ``UnicodeProcessor`` ids) must give
every stage of every golden case: prepared text, phonemes, chunks and token ids. Re-vendor both the reference and
the cases with ``tests/golden/sync.sh``.

The plan cases need the BlueV3 release bundle (RenikudPlus weights, polyg2p data, vocab.json): set
``BLUE_V3_BUNDLE`` to its folder, or have ``notmax123/BlueV3-onnx`` in the Hugging Face cache. Without it they skip.
"""
import json
import os

import numpy as np
import pytest

from src.blue_onnx import TextProcessor, UnicodeProcessor, siteflow

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [json.loads(line) for line in open(os.path.join(HERE, "golden", "cases.jsonl"), encoding="utf-8")]


def _bundle():
    d = os.environ.get("BLUE_V3_BUNDLE")
    if d:
        return d
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download("notmax123/BlueV3-onnx", local_files_only=True)
    except Exception:
        return None


BUNDLE = _bundle()


@pytest.fixture(scope="module")
def front():
    if not BUNDLE or not os.path.exists(os.path.join(BUNDLE, "onnx", "vocab.json")):
        pytest.skip("BlueV3 release bundle not found (set BLUE_V3_BUNDLE)")
    with open(os.path.join(BUNDLE, "onnx", "tts.json"), encoding="utf-8") as f:
        release = json.load(f)["blue_release"]
    fe = os.path.join(BUNDLE, "frontend")
    g2p = TextProcessor(os.path.join(fe, "renikud", "model.onnx"), release=release, frontend_dir=fe)
    up = UnicodeProcessor(os.path.join(BUNDLE, "onnx", "vocab.json"))
    up.release = True
    return g2p, up


def test_cases_vendored():
    assert len(CASES) == 683
    with open(os.path.join(HERE, "golden", "SOURCE")) as f:
        sha = f.read().strip()
    with open(os.path.join(HERE, "..", "src", "blue_onnx", "siteflow.py"), encoding="utf-8") as f:
        assert sha in f.readline()


def _blue_geometry(duration, sample_rate, frame_len):
    """(t_lat, t_mask) as TextToSpeech.sample_noisy_latent computes them (a zero duration: one frame, unmasked,
    where blue_onnx would allocate none; it never reaches the graphs)."""
    from src.blue_onnx import get_latent_mask, latent_frames_for_duration
    dur = np.asarray(duration, dtype=np.float32).reshape(-1)
    t_lat = max(1, latent_frames_for_duration(float(dur.max()), sample_rate, frame_len, 1))
    mask = get_latent_mask((dur * sample_rate).astype(np.int64), frame_len, 1, max_len=t_lat)
    return t_lat, int(mask.sum())


def _ids(up, chunks, lang):
    if not chunks:
        return []
    ids, mask = up(list(chunks), [lang] * len(chunks))
    lengths = mask.sum(axis=(1, 2)).astype(int)
    return [row[:n].tolist() for row, n in zip(ids, lengths)]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden_case(case, request):
    exp = case["expect"]
    if case["kind"] == "geometry":
        got = siteflow.latent_geometry(np.float32(case["duration_s"]), case["sample_rate"], case["frame_len"])
        assert got == (exp["t_lat"], exp["t_mask"])
        assert _blue_geometry(case["duration_s"], case["sample_rate"], case["frame_len"]) == got
        return
    if case["kind"] == "duration":
        from src.blue_onnx import parse_speed_scale, speed_divisor, speed_scale_for
        scale = parse_speed_scale(case["speed_scale"])
        # blue_onnx keeps one scale per voice row; the reference one dict
        assert speed_scale_for([scale] if scale else None, 0, case["lang"]) == exp["scale"]
        div = speed_divisor(case["speed"], [scale] if scale else None, [case["lang"]])
        assert np.float32(np.asarray(div).reshape(-1)[0]) == np.float32(exp["divisor"])
        dur = np.asarray([case["raw_s"]], dtype=np.float32) / div   # as TextToSpeech._infer divides
        assert dur.dtype == np.float32 and dur[0] == np.float32(exp["duration_s"])
        assert _blue_geometry(dur, 44100, 3072) == (exp["t_lat"], exp["t_mask"])
        return
    if case["kind"] == "pack":
        assert siteflow.pack_chunks(case["phonemes"], case["lang"]) == exp["chunks"]
        return
    g2p, up = request.getfixturevalue("front")
    lang = case["lang"]
    if "error" in exp:
        with pytest.raises(ValueError):
            g2p.plan(case["text"], lang)
        return
    plan = g2p.plan(case["text"], lang)
    tids = _ids(up, plan.chunks, lang)
    if case.get("compact"):
        got = siteflow.plan_digest(plan.prepared, plan.phonemes, plan.chunks, tids)
        for key in ("prepared_sha256", "phonemes_sha256", "chunk_count", "total_ids", "max_chunk_ids",
                    "first_chunk", "last_chunk", "chunk_ids_sha256"):
            assert got[key] == exp[key], key
        assert got["words_in_order"]
        return
    assert plan.prepared == exp["prepared"]
    assert siteflow.tag_latin_runs(plan.prepared, lang) == exp["tagged"]
    assert plan.phonemes == exp["phonemes"]
    assert plan.chunks == exp["chunks"]
    assert tids == exp["token_ids"]
