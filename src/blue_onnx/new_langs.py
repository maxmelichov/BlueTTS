"""New-language add-on: extra languages for a release bundle, as extra files next to its graphs.

A bundle that also holds ``new_langs.json``, ``text_encoder_new.onnx`` and ``duration_predictor_new.onnx`` speaks
the languages that file lists. Those languages have their own text encoder and duration predictor (same inputs and
outputs as the bundle's, with a larger character table) and use the bundle's own vector estimator, vocoder, voices
and sampling loop. Every other language never touches these files: without them, or for a language the file does
not list, :class:`~blue_onnx.TextToSpeech` runs exactly as before.

``new_langs.json`` (``format_version`` 1) gives, per language, a ``frontend`` (default ``"chars"``) and the ids of
its ``<lang>`` / ``</lang>`` tags, and per front end its parameters. The only front end so far is ``"chars"``: no
G2P and no text normalizer, the model reads characters (:class:`CharProcessor`). A language whose front end this
version does not know is left out with a warning, so a later bundle can add front ends without breaking this one.
"""

import json
import os
import sys
import unicodedata
from typing import Callable, Optional, Union

import numpy as np

from . import TextToSpeech, length_to_mask, load_onnx

SPEC_FILE = "new_langs.json"
FORMAT_VERSION = 1
FRONTENDS = ("chars",)


def _warn(msg: str) -> None:
    print(f"[WARN] new-language add-on: {msg}", file=sys.stderr)


class CharProcessor:
    """The ``"chars"`` front end: text -> ids, in place of G2P + :class:`~blue_onnx.UnicodeProcessor`.

    ``ids = open_ids + [char_to_id.get(c, unknown_id) for c in clean(text)] + close_ids``, where ``clean`` is the
    rule the add-on was trained with: lower-case, NFC, spaces collapsed, a ``.`` appended unless the text ends in
    ``.``, ``!`` or ``?``. Punctuation the base model knows keeps the base model's ids; every other character has
    an id past the base vocabulary.
    """

    release = False  # read by TextToSpeech: chunks are limited by characters (see NewLangTTS._chunk_fits)

    def __init__(self, spec: dict):
        fe = spec["frontends"]["chars"]
        default = spec.get("default_frontend", "chars")
        self.langs = {code: row for code, row in spec["languages"].items() if row.get("frontend", default) == "chars"}
        self.char_to_id = {c: int(i) for c, i in fe["char_to_id"].items()}
        self.unknown_id = int(fe.get("unknown_id", 0))
        self.max_chars = int(fe.get("max_chunk_chars", 300))
        rules = fe.get("cleaning", {})
        self._lower = bool(rules.get("lowercase", True))
        self._form = rules.get("unicode_normalization", "NFC")
        self._collapse = bool(rules.get("collapse_whitespace", True))
        self._marks = rules.get("terminal_marks", ".!?")
        self._terminal = rules.get("append_terminal", ".")
        self._warned: set = set()

    def clean(self, text: str) -> str:
        t = str(text)
        if self._lower:
            t = t.lower()
        if self._form:
            t = unicodedata.normalize(self._form, t)
        t = " ".join(t.split()) if self._collapse else t.strip()
        return t if t[-1:] in self._marks else t + self._terminal

    def encode(self, text: str, lang: str) -> list:
        row = self.langs[lang.lower()]
        t = self.clean(text)
        unknown = {c for c in t if c not in self.char_to_id} - self._warned
        if unknown:  # as trained: they are sent as the padding id, i.e. not spoken
            self._warned |= unknown
            _warn(f"characters outside its alphabet are not spoken: {sorted(unknown)}")
        return list(row["open_ids"]) + [self.char_to_id.get(c, self.unknown_id) for c in t] + list(row["close_ids"])

    def max_chunk_chars(self, lang: str) -> int:
        return int(self.langs[lang.lower()].get("max_chunk_chars", self.max_chars))

    def __call__(self, text_list: list, lang_list: list, *_unused) -> tuple:
        encoded = [np.array(self.encode(t, lg), dtype=np.int64) for t, lg in zip(text_list, lang_list)]
        lengths = np.array([len(e) for e in encoded], dtype=np.int64)
        text_ids = np.zeros((len(encoded), int(lengths.max())), dtype=np.int64)
        for i, ids in enumerate(encoded):
            text_ids[i, : len(ids)] = ids
        return text_ids, length_to_mask(lengths)


class NewLangTTS(TextToSpeech):
    """:class:`~blue_onnx.TextToSpeech` over the add-on's text encoder and duration predictor and the bundle's own
    vector-estimator and vocoder sessions. The synthesis loop is the parent's, unchanged."""

    min_latent_frames = 0

    def sample_noisy_latent(self, duration: np.ndarray) -> tuple:
        # the add-on's reference renderer never draws fewer than ``min_latent_frames`` frames
        frame = self.base_chunk_size * self.chunk_compress_factor
        floor = np.float32(self.min_latent_frames * frame / self.sample_rate)
        return super().sample_noisy_latent(np.maximum(np.asarray(duration, dtype=np.float32), floor))

    def _chunk_fits(self, lang: str) -> Optional[Callable[[str], bool]]:
        limit = self.text_processor.max_chunk_chars(lang)
        return lambda s: len(s) <= limit


class NewLangs:
    """The add-on of one bundle: which languages it speaks, and (built on first use) the model that speaks them."""

    def __init__(self, onnx_dir: str, spec: dict, base: TextToSpeech, opts, providers):
        self.onnx_dir = onnx_dir
        self.spec = spec
        self.version = spec.get("version")
        self.processor = CharProcessor(spec)
        self.langs = frozenset(self.processor.langs)
        self._base, self._opts, self._providers = base, opts, providers
        self._tts: Optional[NewLangTTS] = None

    @property
    def tts(self) -> NewLangTTS:
        if self._tts is None:
            b, g = self._base, self.spec["graphs"]
            stats = None if b._latent_mean is None else (b._latent_mean, b._latent_std, b._normalizer_scale)
            tts = NewLangTTS(
                b.cfgs, self.processor,
                load_onnx(os.path.join(self.onnx_dir, g["duration_predictor"]), self._opts, self._providers),
                load_onnx(os.path.join(self.onnx_dir, g["text_encoder"]), self._opts, self._providers),
                b.vector_est_ort, b.vocoder_ort,  # the bundle's own sessions, shared
                g2p=None, u_text=b._u_text, u_ref=b._u_ref, latent_stats=stats,
            )
            tts.min_latent_frames = int(self.spec["frontends"]["chars"].get("min_latent_frames", 0))
            self._tts = tts
        return self._tts

    def tts_for(self, lang: Union[str, list]) -> Optional[NewLangTTS]:
        """The add-on model when ``lang`` (one code, or a batch's codes) is an add-on language, else ``None``."""
        codes = [lang] if isinstance(lang, str) else list(lang)
        hits = [isinstance(c, str) and c.lower() in self.langs for c in codes]
        if not any(hits):
            return None
        if not all(hits):
            raise ValueError(
                "one batch cannot mix add-on languages with the bundle's own languages: "
                f"{sorted(set(map(str, codes)))} (add-on: {sorted(self.langs)}); make one call per group"
            )
        return self.tts


def load_new_langs(onnx_dir: str, base: TextToSpeech, opts, providers) -> Optional[NewLangs]:
    """The bundle's add-on, or ``None`` when ``onnx_dir`` has no ``new_langs.json`` (the usual case) or the add-on
    cannot be used with this bundle or this version of the package (said in a warning; the bundle's own languages
    work either way)."""
    path = os.path.join(onnx_dir, SPEC_FILE)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    if spec.get("format_version") != FORMAT_VERSION:
        _warn(f"{SPEC_FILE} has format_version {spec.get('format_version')!r}, this package reads {FORMAT_VERSION}; ignored")
        return None
    model = (base.release or {}).get("model")
    if model and spec.get("base_model") and spec["base_model"] != model:
        _warn(f"made for {spec['base_model']!r}, but the bundle is {model!r}; ignored")
        return None
    for name in spec.get("graphs", {}).values():
        p = os.path.join(onnx_dir, name)
        size = spec.get("files", {}).get(name, {}).get("bytes")
        if not os.path.exists(p) or (size is not None and os.path.getsize(p) != int(size)):
            _warn(f"{name} is missing or incomplete next to {SPEC_FILE}; ignored")
            return None
    default = spec.get("default_frontend", "chars")
    skipped = sorted(c for c, row in spec.get("languages", {}).items() if row.get("frontend", default) not in FRONTENDS)
    if skipped:
        _warn(f"languages with a front end this version does not have are left out: {skipped}")
    addon = NewLangs(onnx_dir, spec, base, opts, providers)
    if not addon.langs:
        return None
    print(f"[INFO] new-language add-on {addon.version}: {', '.join(sorted(addon.langs))}")
    return addon
