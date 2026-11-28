"""New-language add-on: extra languages for a release bundle, as extra files next to it.

A bundle that also holds ``onnx/new_langs.json``, ``onnx/text_encoder_new.onnx``, ``onnx/duration_predictor_new.onnx``
and ``frontend/new_langs/`` speaks the languages that file lists. Those languages have their own text encoder and
duration predictor (same inputs and outputs as the bundle's, with a larger character table) and use the bundle's own
vector estimator, vocoder, voices and sampling loop. Every other language never touches these files: without them,
or for a language the file does not list, :class:`~blue_onnx.TextToSpeech` runs exactly as before.

``new_langs.json`` (``format_version`` 3) gives each language a ``frontend`` and the ids of its ``<lang>`` /
``</lang>`` tags, and each front end its parameters:

- ``"polyg2p"``: the text goes through the add-on's own polyg2p build (``frontend/new_langs/g2p``, a separate
  program: the ``polyg2p`` package that reads the bundle's own languages is not used and not replaced), and the IPA
  gets the base model's ids, as for the bundle's languages.
- ``"chars"``: no G2P. The add-on's text rules (``frontend/new_langs/newlang_norm.py``: numbers read aloud,
  punctuation mapped to the marks the model knows) and then one id per character.
- ``"zh_ipa"`` / ``"yue_ipa"``: Mandarin and Cantonese through the add-on's own front-end modules (shipped next to the
  program, checked by md5) and the polyphone readings of ``g2p zh-readings`` / ``yue-readings``; the IPA gets the base
  model's ids like the ``polyg2p`` route.

Every call of the add-on's program passes ``--data`` with the add-on's data folder (context models, lexicons, packs):
without it the program silently falls back to its built-in tables and the ids differ from the ones trained on.

A language whose front end this version does not know is left out with a warning, so a later bundle can add front
ends without breaking this one. :class:`NewLangFront` is the text path; it must give the ids the add-on was
trained with, so the files it reads are checked against the md5s in ``new_langs.json``.
"""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import unicodedata
from typing import Callable, Optional, Union

import numpy as np

from . import TextToSpeech, length_to_mask, load_onnx
from .cpu import int8_vector_estimator_path
from .ipa_text import normalize_ipa

SPEC_FILE = "new_langs.json"
# Add-on files read, in this order. Each is a separate add-on (own text encoder + duration predictor + front end);
# ``he_plain.json`` is the plain-Hebrew add-on (Hebrew letters, no nikud, no IPA) under its own code ``hep``.
SPEC_FILES = (SPEC_FILE, "he_plain.json", "base_adapter.json")
FORMAT_VERSION = 3
FRONTENDS = ("chars", "polyg2p", "he_plain", "bundle", "zh_ipa", "yue_ipa")

_HE_MARK = "[\u0591-\u05BD\u05BF\u05C1\u05C2\u05C4\u05C5\u05C7]"   # Hebrew combining marks (cantillation, nikud, U+05AF)


def he_plain(t: str, keep_vowel_letters: bool = True) -> str:
    """Hebrew with or without nikud -> plain letters, exactly the rule the plain-Hebrew add-on was trained with
    (``newlang_text.he_plain``): presentation forms decomposed, maqaf/paseq/nun hafukha -> space, sof pasuq -> ``.``,
    marks removed, geresh -> ``'``, gershayim kept inside a word as ``"``, other double quotes dropped, brackets -> ``,``.
    ``keep_vowel_letters=False`` also drops the vowel letters a nikud text marks with U+05AF (defective spelling)."""
    t = unicodedata.normalize("NFKD", str(t))
    t = t.replace("\u05BE", " ").replace("\u05C0", " ").replace("\u05C6", " ").replace("\u05C3", ".")
    if not keep_vowel_letters:
        t = re.sub(f"[\u05D0-\u05EA]{_HE_MARK}*\u05AF{_HE_MARK}*", "", t)
    t = re.sub(_HE_MARK, "", t).replace("\u05F3", "'").replace("\u05F4", '"').replace("\u2026", ",")
    t = re.sub('(?<=[\u05D0-\u05EA])["\u201D\u201C](?=[\u05D0-\u05EA])', "\u05F4", t)
    t = re.sub('["\u201C\u201D\u201E\u00AB\u00BB]', " ", t).replace("\u05F4", '"')
    t = re.sub("[()\\[\\]{}]", ",", t)
    return " ".join(t.split())


def _warn(msg: str) -> None:
    print(f"[WARN] new-language add-on: {msg}", file=sys.stderr)


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _ja_tuple(w) -> tuple:
    """A MeCab token as the text rules' ``ja_readings`` takes it: (surface, UniDic pron, pos1, pos2, pos3, lemma)."""
    f = w.feature
    return (w.surface, getattr(f, "pron", None), getattr(f, "pos1", ""), getattr(f, "pos2", ""), getattr(f, "pos3", ""),
            getattr(f, "lemma", ""))


def _poly_header(path: str) -> dict:
    """Header of a polyphone model file (``G2PT`` magic, u32 length, JSON): the Japanese surface -> code map and policy."""
    with open(path, "rb") as f:
        head = f.read(8)
        return json.loads(f.read(int.from_bytes(head[4:8], "little")))


class _ShimTextVocab:
    """``data.text_vocab`` for the add-on's shipped front-end modules (``g2p_jzh.py``, ``g2p_yue_nan.py``): the bundle's
    own vocabulary and IPA normalisation, which are what the training module computes."""

    def __init__(self, char_to_id: dict):
        self.CHAR_TO_ID = char_to_id

    @staticmethod
    def normalize_text(text, apply_hebrew_fixes=False, **_):
        return normalize_ipa(text)


class NewLangFront:
    """Text -> ids for the add-on's languages, in place of G2P + :class:`~blue_onnx.UnicodeProcessor`.

    Both routes end as ``open_ids + ids + close_ids`` (the language's tag ids from ``new_langs.json``):

    - ``polyg2p``: IPA from the add-on's G2P program, normalized like the bundle's own languages
      (:func:`~blue_onnx.ipa_text.normalize_ipa`), each symbol -> its id in the bundle's vocabulary.
    - ``he_plain`` (plain Hebrew): numbers, dates, prices, percentages read as Hebrew words by the package's own
      Hebrew normalizer (:func:`~blue_onnx.text_norm.prepare_text_for_synthesis`), nikud stripped
      (:func:`he_plain`), then exactly the ``chars`` steps below with the add-on's own character table.
    - ``chars``: ``normalize(text, lang)`` of the add-on's text rules, danda -> ``.``, lower-case, NFKD, format and
      control characters dropped, spaces collapsed, a ``.`` appended unless the text ends in ``.``, ``!`` or ``?``;
      each character -> its id in ``char_to_id``. A character outside that table is dropped (a warning names it).
    """

    release = False  # read by TextToSpeech: chunks are limited by characters (see NewLangTTS._chunk_fits)

    def __init__(self, spec: dict, bundle_dir: str, base_char_to_id: dict, pad_id: int = 0):
        self.bundle_dir = bundle_dir
        self.langs = {c: r for c, r in spec["languages"].items() if r.get("frontend", "chars") in FRONTENDS}
        self.chars = spec["frontends"].get("chars", {})
        self.poly = spec["frontends"].get("polyg2p", {})
        self.fe = spec["frontends"]
        self.char_to_id = {c: int(i) for c, i in self.chars.get("char_to_id", {}).items()}
        self.base_char_to_id, self.pad_id = base_char_to_id, pad_id
        self._norm = None  # the add-on's normalize(text, lang), loaded on the first chars-route text
        self._g2p = None   # path of the add-on's G2P program, checked on the first polyg2p-route text
        self._nn = None    # the loaded text-rules module
        self._asia: dict = {}   # shipped zh / yue modules, loaded on first use
        self._lock = threading.RLock()   # the shipped modules fill their tables lazily, without a lock
        self._warned: set = set()

    def _path(self, rel: str) -> str:
        return os.path.join(self.bundle_dir, *rel.split("/"))

    def _check(self, files: dict, what: str) -> None:
        for rel, md5 in files.items():
            p = self._path(rel)
            if not os.path.exists(p) or _md5(p) != md5:
                raise RuntimeError(f"new-language add-on: {rel} is missing or is not the file the add-on was "
                                   f"trained with ({what}); reinstall the add-on")

    def _rules(self):
        with self._lock:
            return self._rules_locked()

    def _rules_locked(self):
        """The add-on's text-rules module. ``normalizer.env`` (e.g. ``NEWLANG_EU1128=1``, the behaviour the add-on was
        trained with) is set while the module is read: it takes its switches from the environment at import."""
        if self._nn is None:
            n = self.chars["normalizer"]
            self._check(n["files"], "text rules")
            env = {k: str(v) for k, v in n.get("env", {}).items()}
            saved = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                spec = importlib.util.spec_from_file_location("blue_onnx_newlang_norm", self._path(n["module"]))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            self._nn = mod
            self._norm = mod.normalize
        return self._nn

    def _normalize(self, text: str, lang: str) -> str:
        self._rules()
        return self._norm(text, lang)[0]

    def _ja_kana(self, t: str) -> str:
        """Japanese: kanji/kana -> katakana pronunciation, as in training: MeCab + UniDic (``unidic-lite``) tokens, the
        heteronym surfaces of the ``ja-poly`` model take its reading, then the text rules' ``ja_readings`` (numerals and
        counters, context readings, UniDic ``pron``). Needs ``fugashi`` and ``unidic-lite`` (MIT; MeCab BSD-3;
        UniDic-lite under its BSD option): ``pip install fugashi unidic-lite``."""
        if getattr(self, "_ja", None) is None:
            try:
                import fugashi
                import unidic_lite
            except ImportError as e:
                raise RuntimeError("Japanese needs fugashi and unidic-lite: pip install fugashi unidic-lite") from e
            try:  # pinned to unidic-lite, the dictionary of training: a plain Tagger() prefers the full `unidic` if installed
                self._ja = fugashi.Tagger("-d " + unidic_lite.DICDIR)
            except RuntimeError as e:
                raise RuntimeError("Japanese: the unidic-lite dictionary could not be loaded; reinstall it: "
                                   "pip install --force-reinstall unidic-lite") from e
        toks = [list(_ja_tuple(w)) for w in self._ja(t)]
        for k, reading in self._ja_poly_readings(t, toks).items():
            toks[k][1] = reading
        return self._rules().ja_readings([tuple(x) for x in toks])

    def _ja_poly_readings(self, t: str, toks: list) -> dict:
        """{token index: katakana} from the ``ja-poly`` model (``g2p ja-readings``): the surface of each allowed heteronym
        token is replaced by its code in the model's header, one query per token, and the model's reading is taken where
        it decided (the header's probability cut is applied by the program)."""
        cfg = self.chars.get("ja_poly")
        if not cfg:
            return {}
        if "_ja_hdr" not in self.__dict__:
            self._check({cfg["file"]: cfg["md5"]}, "ja-poly model")
            h = _poly_header(self._path(cfg["file"]))
            self._ja_hdr = (h["pu"], set(h["allow"]))
        pu, allow = self._ja_hdr
        qs, meta, pos = [], [], 0
        for k, tk in enumerate(toks):
            s = tk[0]
            if s in pu and pu[s] in allow:
                qs.append(t[:pos] + pu[s] + t[pos + len(s):]); meta.append((k, pos))
            pos += len(s)
        if not qs:
            return {}
        out = self._run([self._program(), "ja-readings", "--data", self._data()], "\n".join(qs) + "\n").split("\n")
        res = {}
        for (k, p), line in zip(meta, out):
            for item in line.split():
                i, _, cls = item.partition(":")
                if i == str(p) and cls.count(":") >= 2:      # "<i>:ja:<surface>:<reading>"
                    res[k] = cls.split(":")[2]
        return res

    def clean(self, text: str, lang: str) -> str:
        c = self.chars
        if self.langs.get(lang, {}).get("frontend") == "he_plain":
            from .text_norm import prepare_text_for_synthesis
            text = he_plain(prepare_text_for_synthesis(str(text), "he", mark_slow=False))
        t = self._normalize(str(text), lang)
        if lang == "ja":
            t = self._ja_kana(t)
        for a, b in c.get("replace", {}).items():
            t = t.replace(a, b)
        t = " ".join(t.split())
        t = unicodedata.normalize(c.get("unicode_normalization", "NFKD"), t.lower())
        drop_cat, drop_ch = set(c.get("drop_categories", ())), set(c.get("drop_chars", ()))
        t = "".join(ch for ch in t if unicodedata.category(ch) not in drop_cat and ch not in drop_ch)
        t = " ".join(t.split())
        return t if t[-1:] in c.get("terminal_marks", ".!?") else t + c.get("append_terminal", ".")

    def _program(self) -> str:
        if self._g2p is None:
            self._check({self.poly["binary"]: self.poly["md5"]}, "polyg2p build")
            self._check(self.poly.get("data_files", {}), "polyg2p data")
            self._g2p = self._path(self.poly["binary"])
            if not os.access(self._g2p, os.X_OK):  # a download does not keep the executable bit
                os.chmod(self._g2p, os.stat(self._g2p).st_mode | 0o111)
        return self._g2p

    def _data(self) -> str:
        if not self.poly.get("data"):
            raise RuntimeError("new-language add-on: its polyg2p program has no data folder in new_langs.json; reinstall the add-on")
        return self._path(self.poly["data"])

    @staticmethod
    def _run(cmd: list, text: str) -> str:
        return subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8", check=True).stdout

    def ipa(self, text: str, lang: str) -> str:
        line = " ".join(str(text).split())
        return self._run([self._program(), lang, "--data", self._data()], line + "\n").split("\n")[0]

    # ---- Mandarin / Cantonese: the add-on's own front-end modules (frontends.zh_ipa / yue_ipa) -------------------------
    def _asia_module(self, key: str):
        """Load a shipped module (md5-checked) with ``data.text_vocab`` bound to the bundle's vocabulary and IPA rules."""
        with self._lock:
            return self._asia_module_locked(key)

    def _asia_module_locked(self, key: str):
        if key not in self._asia:
            cfg = self.fe[key]
            self._check(cfg["files"], f"{key} front end")
            shim, saved = _ShimTextVocab(self.base_char_to_id), {k: sys.modules.get(k) for k in ("data", "data.text_vocab")}
            import types
            pkg = types.ModuleType("data"); pkg.__path__ = []; pkg.text_vocab = shim
            sys.modules["data"], sys.modules["data.text_vocab"] = pkg, shim
            try:
                spec = importlib.util.spec_from_file_location(f"blue_onnx_{key}", self._path(cfg["module"]))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            finally:
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v
            mod._text_vocab_shim = shim      # the module's functions import it lazily (yue_ipa)
            if hasattr(mod, "_lex_init"):
                mod._lex_init()              # tables filled here, once, not racily on the first two texts
            self._asia[key] = mod
        return self._asia[key]

    def _readings(self, kind: str, text: str) -> dict:
        """{character index: reading} of ``g2p <kind>-readings`` (zh, yue) for one line."""
        out = self._run([self._program(), f"{kind}-readings", "--data", self._data()], text.replace("\n", " ") + "\n")
        res = {}
        for item in out.split("\n")[0].split():
            i, _, r = item.partition(":")
            res[int(i)] = r
        return res

    def zh_ipa(self, text: str) -> str:
        """Mandarin: the shipped ``g2p_jzh`` front end with the keyword rules of ``frontends.zh_ipa.rules_off`` switched off and,
        when ``poly_chars`` is set, the ``zh-poly`` readings for those characters (为 地): the front end the labels were made with."""
        g = self._asia_module("zh_ipa")
        if "_zh_ready" not in self.__dict__:
            g._ZOFF.clear(); g._ZOFF.update(self.fe["zh_ipa"]["rules_off"]); self._zh_ready = True
        chars = self.fe["zh_ipa"].get("poly_chars", "")
        rd = {}
        if chars:
            pre = g._prep_text(text)
            rd = {i: r for i, r in self._readings("zh", pre).items() if i < len(pre) and pre[i] in chars}
        return g.zh_ipa(text, variant="cn", readings=rd)

    def yue_ipa(self, text: str) -> str:
        """Cantonese: the shipped ``g2p_yue_nan`` front end (ToJyutping), with the ``yue-poly`` reading wherever the model
        knows the character and differs from ToJyutping's."""
        import ToJyutping
        g = self._asia_module("yue_ipa")
        nfkc = unicodedata.normalize("NFKC", text).replace("\n", " ")
        rd = self._readings("yue", nfkc)
        orig = ToJyutping.get_jyutping_list

        def patched(t):
            lst = orig(t)
            if not rd or t != nfkc or len(lst) != len(t):
                return lst
            return [(ch, rd[i]) if i in rd and jp and rd[i] != jp else (ch, jp) for i, (ch, jp) in enumerate(lst)]

        ToJyutping.get_jyutping_list = patched
        try:
            return g.yue_ipa(text)[0]
        finally:
            ToJyutping.get_jyutping_list = orig

    def encode(self, text: str, lang: str) -> list:
        lang = lang.lower()
        row = self.langs[lang]
        fe = row.get("frontend", "chars")
        if fe in ("polyg2p", "zh_ipa", "yue_ipa"):
            if fe == "polyg2p":
                if row.get("text_rules"):    # the language's training text went through the text rules before the program
                    text = self._normalize(str(text), lang)
                ipa = normalize_ipa(self.ipa(text, lang), lang=lang)
            else:
                ipa = normalize_ipa(self.zh_ipa(str(text)) if fe == "zh_ipa" else self.yue_ipa(str(text)), lang=lang)
            for a_, b_ in row.get("ipa_fold", {}).items():   # vocabulary folds applied to the training labels (el ';' -> '?')
                ipa = ipa.replace(a_, b_)
            unknown = {c for c in ipa if c not in self.base_char_to_id}
            ids = [self.base_char_to_id.get(c, self.pad_id) for c in ipa]   # as the bundle's own languages
        else:
            t = self.clean(text, lang)
            unknown = {c for c in t if c not in self.char_to_id}
            ids = [self.char_to_id[c] for c in t if c in self.char_to_id]   # as trained: dropped, not padded
        if unknown - self._warned:
            _warn(f"{lang}: symbols outside its alphabet are not spoken: {sorted(unknown - self._warned)}")
            self._warned |= unknown
        return list(row["open_ids"]) + ids + list(row["close_ids"])

    def max_chunk_chars(self, lang: str) -> int:
        row = self.langs[lang.lower()]
        kind = row.get("frontend", "chars")
        fe = self.poly if kind == "polyg2p" else self.fe.get(kind, {}) if kind in ("zh_ipa", "yue_ipa") else self.chars
        return int(row.get("max_chunk_chars", fe.get("max_chunk_chars", self.poly.get("max_chunk_chars", 300))))

    def __call__(self, text_list: list, lang_list: list, *_unused) -> tuple:
        encoded = [np.array(self.encode(t, lg), dtype=np.int64) for t, lg in zip(text_list, lang_list)]
        lengths = np.array([len(e) for e in encoded], dtype=np.int64)
        text_ids = np.zeros((len(encoded), int(lengths.max())), dtype=np.int64)
        for i, ids in enumerate(encoded):
            text_ids[i, : len(ids)] = ids
        return text_ids, length_to_mask(lengths)


# the bundle's sentence rule (period, ?, ! then a space), plus 。！？ (no space needed) and ؟ । ॥ then a space
_NEW_SENTENCE_RE = re.compile(r"(?<=[.!?؟।॥])\s+|(?<=[。！？])\s*")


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

    def _chunk_opts(self, lang: str) -> dict:
        """Sentence ends and cut marks of the add-on's scripts: Japanese 。！？ (no space after them, and packed
        sentences are joined without one, as Japanese is written), Arabic ؟ ، ؛, Devanagari । ॥, full-width
        ，；： and 、. Without them a Japanese paragraph is one "sentence" cut at a character inside a word."""
        return dict(sentence_re=_NEW_SENTENCE_RE, cut_marks=",;:、，；：،؛",
                    joiner="" if lang.lower() == "ja" else " ")


class NewLangs:
    """The add-on of one bundle: which languages it speaks, and (built on first use) the model that speaks them."""

    def __init__(self, onnx_dir: str, spec: dict, base: TextToSpeech, opts, providers):
        self.onnx_dir = onnx_dir
        self.spec = spec
        self.version = spec.get("version")
        tp = base.text_processor
        self.processor = NewLangFront(spec, os.path.dirname(os.path.abspath(onnx_dir)),
                                      getattr(tp, "_char_to_id", None) or {}, int(getattr(tp, "pad_id", 0)))
        self.langs = frozenset(self.processor.langs)
        fes = {r.get("frontend", "chars") for r in self.processor.langs.values()}
        self.bundle_route = fes == {"bundle"}
        if "bundle" in fes and not self.bundle_route:
            raise ValueError("an add-on file lists either bundle languages (frontend 'bundle') or its own front ends, not both")
        if {"he", "yi"} & self.langs and self.bundle_route:
            raise ValueError("Hebrew and Yiddish never go through an adapter vector estimator")
        self._base, self._opts, self._providers = base, opts, providers
        self._tts: Optional[NewLangTTS] = None

    def _vector_estimator(self):
        """The bundle's vector-estimator session, or the add-on's own (``graphs.vector_estimator``: a language-gated
        adapter inside the flow, release/export_vf_adapter.py), opened at the bundle's precision. Bundle languages
        that no add-on lists keep the bundle's session: the adapter graph never runs for them."""
        b, g = self._base, self.spec["graphs"]
        if "vector_estimator" not in g:
            return b.vector_est_ort
        p = os.path.join(self.onnx_dir, g["vector_estimator"])
        if getattr(b, "_precision", "fp32") == "int8":
            p = int8_vector_estimator_path(self.onnx_dir, p) or p
        return load_onnx(p, self._opts, self._providers)

    @property
    def tts(self) -> TextToSpeech:
        if self._tts is None:
            b, g = self._base, self.spec["graphs"]
            stats = None if b._latent_mean is None else (b._latent_mean, b._latent_std, b._normalizer_scale)
            if self.bundle_route:   # bundle languages (en de es it ru) on the adapter's vector estimator, bundle text path
                tts = TextToSpeech(
                    b.cfgs, b.text_processor,
                    load_onnx(os.path.join(self.onnx_dir, g["duration_predictor"]), self._opts, self._providers) if "duration_predictor" in g else b.dp_ort,
                    load_onnx(os.path.join(self.onnx_dir, g["text_encoder"]), self._opts, self._providers) if "text_encoder" in g else b.text_enc_ort,
                    self._vector_estimator(), b.vocoder_ort,
                    g2p=b.g2p, u_text=b._u_text, u_ref=b._u_ref, latent_stats=stats,
                )
                tts.bundle_route = True
                self._tts = tts
                return tts
            tts = NewLangTTS(
                b.cfgs, self.processor,
                load_onnx(os.path.join(self.onnx_dir, g["duration_predictor"]), self._opts, self._providers),
                load_onnx(os.path.join(self.onnx_dir, g["text_encoder"]), self._opts, self._providers),
                self._vector_estimator(), b.vocoder_ort,  # the bundle's own sessions, shared (unless the add-on has its own flow)
                g2p=None, u_text=b._u_text, u_ref=b._u_ref, latent_stats=stats,
            )
            tts.min_latent_frames = int(self.spec.get("inference", {}).get("min_latent_frames", 0))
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


class AddonSet:
    """Several add-ons in one bundle (e.g. the new languages and plain Hebrew): each language belongs to one of them.
    Only built when more than one add-on file is present; with one, :func:`load_new_langs` returns that add-on itself."""

    def __init__(self, addons: list):
        self.addons = list(addons)
        self.langs = frozenset().union(*(a.langs for a in self.addons))
        self.version = ",".join(str(a.version) for a in self.addons)

    def tts_for(self, lang: Union[str, list]) -> Optional[NewLangTTS]:
        codes = [lang] if isinstance(lang, str) else list(lang)
        owner = [next((a for a in self.addons if isinstance(c, str) and c.lower() in a.langs), None) for c in codes]
        if all(o is None for o in owner):
            return None
        if any(o is not owner[0] for o in owner):
            raise ValueError(
                "one batch cannot mix languages of different add-ons or of the bundle: "
                f"{sorted(set(map(str, codes)))}; make one call per group"
            )
        return owner[0].tts


def load_new_langs(onnx_dir: str, base: TextToSpeech, opts, providers):
    """The bundle's add-on(s): ``None`` when ``onnx_dir`` holds none of :data:`SPEC_FILES` (the usual case), the one
    add-on when one is present (exactly as before plain Hebrew existed), an :class:`AddonSet` when several are."""
    addons = [a for a in (_load_one(onnx_dir, f, base, opts, providers) for f in SPEC_FILES) if a is not None]
    if not addons:
        return None
    return addons[0] if len(addons) == 1 else AddonSet(addons)


def _load_one(onnx_dir: str, spec_file: str, base: TextToSpeech, opts, providers) -> Optional[NewLangs]:
    """One add-on, or ``None`` when ``onnx_dir`` has no ``spec_file`` or the add-on cannot be used with this bundle
    or this version of the package (said in a warning; the bundle's own languages work either way)."""
    SPEC_FILE = spec_file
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
    skipped = sorted(c for c, row in spec.get("languages", {}).items() if row.get("frontend", "chars") not in FRONTENDS)
    if skipped:
        _warn(f"languages with a front end this version does not have are left out: {skipped}")
    addon = NewLangs(onnx_dir, spec, base, opts, providers)
    if not addon.langs:
        return None
    print(f"[INFO] new-language add-on {addon.version}: {', '.join(sorted(addon.langs))}")
    return addon
