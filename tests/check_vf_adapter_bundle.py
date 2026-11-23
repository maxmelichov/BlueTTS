"""Real-graph proof for the vector-field adapter runtime (not a unit test: needs a release bundle and an exported adapter).

usage: python tests/check_vf_adapter_bundle.py BUNDLE ADAPTER_DIR OUT [--precision fp32|int8]
  BUNDLE       release bundle (onnx/, voices/, frontend/), e.g. package/build_final_v5/bundle (with the new-language add-on)
  ADAPTER_DIR  release/export_vf_adapter.py output (onnx/vector_estimator_new.onnx, onnx/vf_adapter.json)
Builds two bundles of symlinks under OUT: `plain` (the bundle as shipped) and `adapter` (the same + vector_estimator_new.onnx,
new_langs.json with graphs.vector_estimator, base_adapter.json listing en de es it ru with the bundle's own front end).
Renders the same texts, voice and seed through both and through the original folder:
  he, yi: byte-identical in all three (the adapter graph never runs for them)
  en, fr: plain == original; adapter differs (the adapter is live) and the adapter graph is the session used
Exit 0 = pass."""
import argparse, json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.blue_onnx import load_text_to_speech, load_voice_style

ap = argparse.ArgumentParser(); ap.add_argument("bundle"); ap.add_argument("adapter"); ap.add_argument("out"); ap.add_argument("--precision", default="fp32")
a = ap.parse_args()
B, AD = os.path.abspath(a.bundle), os.path.abspath(a.adapter)
spec_ad = json.load(open(os.path.join(AD, "onnx", "vf_adapter.json")))
GRAPH = spec_ad["graph"]


def farm(dst, extra):
    if os.path.exists(dst): shutil.move(dst, dst + ".old")      # never rm: an older farm is moved aside
    os.makedirs(os.path.join(dst, "onnx"))
    for e in os.listdir(B):
        if e != "onnx": os.symlink(os.path.join(B, e), os.path.join(dst, e))
    for e in os.listdir(os.path.join(B, "onnx")):
        if e not in extra: os.symlink(os.path.join(B, "onnx", e), os.path.join(dst, "onnx", e))
    for name, content in extra.items():
        p = os.path.join(dst, "onnx", name)
        if isinstance(content, str): os.symlink(content, p)
        else: json.dump(content, open(p, "w"), indent=1)
    return os.path.join(dst, "onnx")


base_model = json.load(open(os.path.join(B, "onnx", "tts.json"))).get("blue_release", {}).get("model")
nl = json.load(open(os.path.join(B, "onnx", "new_langs.json")))
nl["graphs"] = dict(nl["graphs"], vector_estimator=GRAPH)
gates = set(spec_ad["gate_langs"])
nl["languages"] = {k: v for k, v in nl["languages"].items() if k in gates}
base_ad = {"format": "blue-base-adapter", "format_version": 3, "version": "adapter-test", "base_model": base_model or nl.get("base_model"),
           "graphs": {"vector_estimator": GRAPH}, "frontends": {}, "languages": {l: {"frontend": "bundle"} for l in ("en", "de", "es", "it", "ru") if l in gates}}
d_plain = farm(os.path.join(a.out, "plain"), {})
d_ad = farm(os.path.join(a.out, "adapter"), {GRAPH: os.path.join(AD, "onnx", GRAPH), "new_langs.json": nl, "base_adapter.json": base_ad})
voice = sorted(f for f in os.listdir(os.path.join(B, "voices")) if f.endswith(".json"))[0]
style = load_voice_style([os.path.join(B, "voices", voice)])
TEXTS = {"he": "שלום, מה שלומך היום? אני מקווה שהכול בסדר.", "yi": "דער טאָג איז שיין, און מיר גייען שפּאַצירן.",
         "en": "Hello there, how are you doing today?", "fr": "Bonjour, comment allez-vous aujourd'hui ?"}


def render(onnx_dir):
    tts = load_text_to_speech(onnx_dir, precision=a.precision); out = {}
    for lg, t in TEXTS.items():
        np.random.seed(11)
        try:
            w, _ = tts(t, lg, style, 8, normalize_text=False)
            out[lg] = np.asarray(w, np.float32)
        except Exception as e:
            out[lg] = f"error: {type(e).__name__}: {e}"
    return tts, out


_, R0 = render(os.path.join(B, "onnx")); _, R1 = render(d_plain); tA, R2 = render(d_ad)
eq = lambda x, y: isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and x.shape == y.shape and x.tobytes() == y.tobytes()
ok = True; rep = {}
for lg in TEXTS:
    same01, same02 = eq(R0[lg], R1[lg]), eq(R0[lg], R2[lg])
    want = (same01 and same02) if lg in ("he", "yi") else (same01 and not same02 and isinstance(R2[lg], np.ndarray))
    ok &= want; rep[lg] = dict(original_eq_plain=same01, original_eq_adapter=same02, pass_=want,
                               err={k: v for k, v in (("orig", R0[lg]), ("adapter", R2[lg])) if isinstance(v, str)} or None)
    print(f"[check] {lg}: original == plain {same01}; original == adapter {same02} -> {'PASS' if want else 'FAIL'}" + (f" {rep[lg]['err']}" if rep[lg]['err'] else ""), flush=True)
used = {lg: os.path.basename(getattr(tA._new_lang_tts(lg), "vector_est_ort", None)._model_path) if tA._new_lang_tts(lg) is not None and hasattr(tA._new_lang_tts(lg).vector_est_ort, "_model_path") else None for lg in TEXTS}
print(f"[check] vector-estimator file per language with the adapter installed: {used}", flush=True)
json.dump(dict(precision=a.precision, results=rep, sessions=used, ok=bool(ok)), open(os.path.join(a.out, f"check_{a.precision}.json"), "w"), indent=1, default=str)
print("[check] PASS" if ok else "[check] FAIL"); sys.exit(0 if ok else 1)
