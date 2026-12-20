# Vendored from BlueV3 site_flow.py at f4c3d7ccaa107a15119b5ff86b492c93addf1b74 (f4c3d7c) by tests/golden/sync.sh. Do not edit:
# change the reference in BlueV3, regenerate its golden cases, and re-run the script.
# The only change: blue_ipa.normalize_ipa is imported from blue_onnx.ipa_text (the same function).
"""The bluetts.com reading of text, for the RunPod serverless image.

A port of the live site's front end and per-chunk inference (``js/bluetts-text.js``
``prepareText`` / ``phonemize`` / ``ChunkPacker``, ``js/onnx-web-worker.js``
``synthesize`` / ``chunkFront`` / ``chunkBack`` / ``limitPeak``), by way of the
stage-verified Rust port in MamboTTS ``crates/blue-rs`` (handling.rs, chunking.rs,
phonemize.rs, ipa.rs, lib.rs). Keep it in step with those rather than improving it
here: the point is that the bot says a text exactly as the site does.

What the site does, and therefore what this does:

- ``prepare_text``: Hebrew through heb-tts-normalizer at its defaults and nothing
  else; Russian through the site's number reading (a port of blue_onnx
  ``text_norm.py``); en/de/es/it only trimmed (polyg2p reads numbers itself).
- Hebrew text gets its Latin runs wrapped in ``<en>`` and each run is read by
  English polyg2p; inline ``<xx>...</xx>`` spans are read span by span.
- G2P over the whole prepared text (Russian a sentence at a time), then the
  phonemes cut by ``ChunkPacker`` in sentence mode: at most 300 ids and 300 code
  points a chunk, an over-long sentence cut at ``,;:`` first and then at a space,
  sentences under three words held for the next.
- Per chunk: ids wrapped ``<lang>...</lang>``, duration = raw / (speed *
  speed_scale[lang]) in float32 (no pace blend; ``speed_scale`` is the voice JSON's
  per-language calibration of BlueV3 v3.0.1, 1.0 for a language it does not list), latent width and mask rounded as the site rounds them, numpy
  ``default_rng(42)`` noise fresh for every chunk, 8 Euler steps with CFG inside
  the graph (one run a step), the vocoder fed the normalised latent, a peak limit
  of 0.95 per chunk (attenuation only), 0.1 s of silence between chunks, no edge
  trim, no loudness normalisation.

Additions the site lacks, for the bot (each marked "NOT the site's" below; the
golden file tests/golden/cases.jsonl pins them for every port, and the site and
blue-rs adopt them): pictographs its emoji ranges miss are removed; inline tags
are flattened (nested spans, unknown tags, stray "<" ">"); a one-line Hebrew list
is put one item a line; en/de/es/it phone numbers are read digit by digit; an
e-mail address in he/en/de/es/it text is read whole, in English, digits one by
one; an over-long sentence is cut at a ",;:" past its first 24 code points before
a space. Round 2 (``normalize_before`` / ``normalize_after``, the expanded issue
list): phone numbers in every language (UK "(0)" trunks, Hebrew and Russian
included), cards, fractions, scores, versions, minus signs, arithmetic, ranges,
ISO dates, degrees, units, Russian ordinals/dates/years/currency/thousands,
leading zeros, "1.5x", "פרק 1", URLs, handles, Markdown, bullets, bidi and
zero-width marks, control characters, © ® ™, typographic quotes, maqaf and
Cyrillic inside Hebrew; Latin all-caps acronyms read as letters
(``spell_acronyms``); spans are prepared in their own language
(``bot_prepare``). ``SiteFrontEnd(bot_rules=False)`` is the site exactly.

Known difference from the site: Russian G2P. The site runs its own port of
Russian-G2P (RUAccent); this, like the Rust port, uses polyg2p's Russian, the G2P
the release ships for it. RenikudPlus is called with speaker 0 for every voice,
as the site does.

The text functions need no model; ``SiteFrontEnd`` needs a RenikudPlus G2P (for
Hebrew) and a polyg2p phonemizer (for the rest); ``SiteEngine`` needs the four
ONNX sessions. ``from_app(app)`` builds both from app.py's loaded objects.
"""
from __future__ import annotations

import json
import os
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import regex as re

from .ipa_text import normalize_ipa

# ── JavaScript / Python character classes, as the site spells them ─────────────

# JavaScript's \s: WhiteSpace and LineTerminator (U+FEFF in, U+0085 out).
_JS_SPACE_CHARS = (
    "\t\n\x0b\x0c\r          "
    "        　﻿"
)
JS_S = r"[\t\n\x0B\x0C\r    -     　﻿]"
JS_NS = r"[^\t\n\x0B\x0C\r    -     　﻿]"
# Python's \w on str, as the site spells it.
PY_W = r"\p{L}\p{N}_"
PY_D = r"\p{Nd}"
PY_S = r"[\t\n\x0B\x0C\r \x1C-\x1F\u0085   -     　]"
LATIN_L = r"A-Za-zÀ-ÖØ-öø-ɏ"

# The release's operating point (tts.json blue_release.inference) and the site's.
MAX_CHUNK_TOKENS = 300
MAX_CHUNK_CHARS = 300
FRAGMENT_WORDS = 3
CUT_MARKS = ",;:"
CUT_MIN_CHARS = 24   # a clause cut leaves at least this much before it
JOIN_SILENCE_S = 0.1
PEAK_LIMIT = 0.95
SEED = 42
DEFAULT_STEPS = 8
DEFAULT_CFG_SCALE = 4.0
# BlueV3 v3.0.1's operating point (tts.json blue_release.inference.speed): with the
# voices' speed_scale, 1.0 is natural read-speech pace in every language.
DEFAULT_SPEED = 1.0
SPEED_FLOOR = 1e-6
POLY_LANGS = ("en", "de", "es", "it")
LANGS = ("he", "en", "es", "de", "it", "ru")


def default_speed(lang: str) -> float:
    """The release's speed, 1.0 for every language (v3.0.1). Until v3.0.0 the site
    sent 0.9 for Hebrew and 0.95 for the rest; the voices' ``speed_scale`` replaces
    that per-language tuning."""
    return DEFAULT_SPEED


# ── per-voice speed calibration (BlueTTS main, PR #61) ─────────────────────────

def parse_speed_scale(value: Any, source: str = "voice JSON") -> Optional[dict]:
    """A voice JSON's optional ``speed_scale``: {language: positive factor}, or None
    (= 1.0 for every language). Raises ValueError on anything else, as blue_onnx's
    ``parse_speed_scale`` does."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{source}: speed_scale must be an object of language -> number, "
                         f"got {type(value).__name__}")
    out = {}
    for lang, factor in value.items():
        try:
            f = float(factor)
        except (TypeError, ValueError):
            raise ValueError(f"{source}: speed_scale[{lang!r}] is not a number: {factor!r}") from None
        if not (np.isfinite(f) and f > 0):
            raise ValueError(f"{source}: speed_scale[{lang!r}] must be a positive finite number, got {factor!r}")
        out[str(lang)] = f
    return out


def speed_scale_for(scale: Optional[dict], lang: str) -> float:
    """The voice's factor for ``lang``: the entry for the code as given, else for its
    canonical code ("en-us" -> "en", "ge" -> "de"), else 1.0 (blue_onnx
    ``speed_scale_for``)."""
    if not scale:
        return 1.0
    factor = scale.get(lang)
    if factor is None and isinstance(lang, str):
        factor = scale.get(canonical_lang(lang))
    return 1.0 if factor is None else float(factor)


def speed_divisor(speed: float, scale: Optional[dict], lang: str) -> float:
    """What the duration predictor's seconds are divided by: ``max(speed *
    speed_scale[lang], 1e-6)``, the product in float64 (blue_onnx ``speed_divisor``).
    The division itself is float32 (the divisor rounded to float32 first)."""
    return max(float(speed) * speed_scale_for(scale, lang), SPEED_FLOOR)


def chunk_duration(raw: Any, speed: float, scale: Optional[dict], lang: str) -> np.float32:
    """Seconds for one chunk: float32(raw) / float32(speed_divisor(...))."""
    return np.float32(np.float32(raw) / np.float32(speed_divisor(speed, scale, lang)))


def is_js_space(c: str) -> bool:
    return c in _JS_SPACE_CHARS


def js_trim(s: str) -> str:
    return s.strip(_JS_SPACE_CHARS)


_JS_SPACES_RE = re.compile(JS_S + "+")


def js_collapse_spaces(text: str) -> str:
    return _JS_SPACES_RE.sub(" ", text)


def canonical_lang(lang: str) -> str:
    """``canonicalLang``: ``ge`` is ``de``, ``en-us`` is ``en``, ``ru-ru`` is ``ru``."""
    lower = (lang or "").lower()
    return {"ge": "de", "en-us": "en", "ru-ru": "ru"}.get(lower, lower)


def model_lang(lang: str) -> str:
    """A request's language as the model's tag code, or ValueError (Rust ``Language``)."""
    code = (lang or "").strip().lower()
    code = {"en-us": "en", "ge": "de", "ru-ru": "ru"}.get(code, code)
    if code not in LANGS:
        raise ValueError(f"unsupported language code {lang!r}; expected he, en, es, de, it, or ru")
    return code


# ── emoji, tags ────────────────────────────────────────────────────────────────

_EMOJI_RE = re.compile(
    "[\U0001f600-\U0001f64f\U0001f300-\U0001f5ff\U0001f680-\U0001f6ff\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff\U0001f800-\U0001f8ff\U0001f900-\U0001f9ff\U0001fa00-\U0001fa6f"
    "\U0001fa70-\U0001faff☀-⛿✀-➿\U0001f1e6-\U0001f1ff]+"
)


# NOT the site's (an addition for the bot): what the site's EMOJI_RE misses. Its
# ranges leave the emoji variation selector of "❤️" (U+FE0F), the zero-width
# joiner of family/profession emoji and pictographs outside them ("⭐" U+2B50,
# "⌚", "⏰", "⬆️") in the text; the vocab has none of them, so each became a pad id
# in the middle of the chunk. Removed from the raw text before prepareText.
# Tag characters (U+E0020..E007F) spell subdivision flags ("🏴󠁧󠁢󠁥󠁮󠁧󠁿"); a pictograph run
# and the spaces around it become one space, so no double spaces are left behind.
_PICTOGRAPH_RE = re.compile(
    r"[ \t]*(?:{p})(?:[ \t]*(?:{p}))*[ \t]*".format(
        p=r"\p{Emoji_Presentation}|\p{Extended_Pictographic}(?=️)|[︎️‍⃣]"
          r"|[\U000E0020-\U000E007F]|[©®™]"))


_PICTO_CLOSE = ".,!?;:…)]}»\"'”’\n"


_KEYCAP_SYMBOL_RE = re.compile(r"[#*]\ufe0f?\u20e3")


def strip_pictographs(text: str) -> str:
    """"#️⃣" and "*️⃣" keycaps are removed whole (a digit keycap keeps its digit).
    A pictograph run (and the spaces and tabs around it) becomes one space, or
    nothing at the start of a line or the text, at its end or before a newline or
    closing punctuation ("done 🎉." is "done.")."""
    def repl(m: "re.Match") -> str:
        s, e = m.start(), m.end()
        if s == 0 or text[s - 1] == "\n" or e == len(text) or text[e] in _PICTO_CLOSE:
            return ""
        return " "
    text = _KEYCAP_SYMBOL_RE.sub("", text)
    return _PICTOGRAPH_RE.sub(repl, text)


# NOT the site's (an addition for the bot): inline tags made flat before anything
# reads them. A tag the model has no language for ("<b>") is dropped, nested
# language spans ("<en>a <he>b</he> c</en>") become a flat run of spans, each text
# piece inside its innermost language, and a "<" or ">" that is not part of a tag
# ("3 < 5") becomes a space. The site's span regex is not nesting-aware: it paired
# an opening tag with the first closer and its tag stripper removed everything
# between a stray "<" and the next ">", words included.
_ANY_NAMED_TAG_RE = re.compile(r"</?([A-Za-z][A-Za-z0-9_-]*)>")


def flatten_tags(text: str) -> str:
    stack: List[str] = []
    out: List[str] = []

    def emit(piece: str) -> None:
        piece = piece.replace("<", " ").replace(">", " ")
        if not piece:
            return
        if stack and piece.strip():
            out.append(f"<{stack[-1]}>{piece}</{stack[-1]}>")
        else:
            out.append(piece)

    last = 0
    for m in _ANY_NAMED_TAG_RE.finditer(text):
        emit(text[last:m.start()])
        last = m.end()
        try:
            code = model_lang(m.group(1))
        except ValueError:
            continue   # not a language: dropped
        if m.group(0).startswith("</"):
            if code in stack:
                del stack[len(stack) - 1 - stack[::-1].index(code):]
            elif stack:   # a mismatched closer ("<he>...</en>") closes the open span
                stack.pop()
            out.append(" ")
        else:
            stack.append(code)
            out.append(" ")
    emit(text[last:])
    return "".join(out)


def strip_emoji(text: str) -> str:
    """``stripEmoji``: pictographs out, whitespace collapsed, trimmed."""
    return js_trim(js_collapse_spaces(_EMOJI_RE.sub(" ", text)))


# The site's LANG_TAG_RE, /<\/?\w+>/g: JavaScript's \w is ASCII.
_LANG_TAG_RE = re.compile(r"</?[A-Za-z0-9_]+>")


def strip_lang_tags(text: str) -> str:
    return _LANG_TAG_RE.sub("", text)


_INLINE_SPAN_RE = re.compile(r"<([A-Za-z0-9_]+)>([\s\S]*?)</\1>")


def has_inline_lang(text: str) -> bool:
    return _INLINE_SPAN_RE.search(text) is not None


# ── prepareText ────────────────────────────────────────────────────────────────

def hebrew_normalize(text: str) -> str:
    """heb-tts-normalizer 0.2.0 at its default reading style (the site's wasm build
    of the same crate)."""
    from heb_tts_normalizer import normalize

    return normalize(text)


def prepare_text(text: str, lang: str, protect_spans: bool = False) -> str:
    """``prepareText(text, lang, heNormalize)``: the text a language's G2P reads.

    ``protect_spans`` (NOT the site's, the bot passes True): the text outside inline
    ``<xx>...</xx>`` spans is prepared in the base language and each span's content in
    its own language. The site's call ran heb-tts-normalizer over spans too: digits
    inside an ``<en>`` span became Hebrew words ("<en>call 5</en>" as
    "<en>call חמש</en>") and "$" was dropped; a ``<he>`` span inside English text was
    not normalised at all."""
    code = canonical_lang(lang)
    if protect_spans and _INLINE_SPAN_RE.search(text):
        def keep_ws(piece: str, lg: str) -> str:
            if not piece.strip():
                return piece
            core = prepare_text(piece, lg)
            lead = piece[:len(piece) - len(piece.lstrip())]
            trail = piece[len(piece.rstrip()):]
            return f"{' ' if lead else ''}{core}{' ' if trail else ''}"

        out, last = [], 0
        for m in _INLINE_SPAN_RE.finditer(text):
            out.append(keep_ws(text[last:m.start()], code))
            try:
                inner_lang = model_lang(m.group(1))
            except ValueError:
                inner_lang = None
            inner = keep_ws(m.group(2), inner_lang) if inner_lang else m.group(2)
            out.append(f"<{m.group(1)}>{inner}</{m.group(1)}>")
            last = m.end()
        out.append(keep_ws(text[last:], code))
        return js_trim("".join(out))
    if code == "ru":
        t = prepare_text_for_synthesis_ru(text).replace("【", " ").replace("】", " ")
        return js_trim(re.sub(r"[ \t]+", " ", t))
    if code == "he":
        return js_trim(hebrew_normalize(text))
    return js_trim(text)


# ── tagLatinRuns (blue_onnx/ipa_text.py, BlueTTS a6cc157) ──────────────────────

_LATIN_WORD = rf"{PY_D}*[{LATIN_L}][{LATIN_L}{PY_D}]*(?:['’.\-][{LATIN_L}{PY_D}]+)*"
_LATIN_RUN_RE = re.compile(
    rf"{_LATIN_WORD}(?:{PY_S}+(?:{_LATIN_WORD}|{PY_D}+(?:[.,]{PY_D}+)*(?![{LATIN_L}{PY_D}])))*"
)
_SPAN_OR_TAG_RE = re.compile(rf"<([{PY_W}]+)>[\s\S]*?</\1>|</?[{PY_W}]+>")
_CAPS_TAIL_RE = re.compile(r"(?<=[a-z])(?=[A-Z]{2,}(?![A-Za-z]))")
_MN_RE = re.compile(r"\p{Mn}")


def english_run(run: str) -> str:
    """``englishRun``: accents dropped ("café" as "cafe") and an all-capitals tail
    after a lower-case letter apart ("BlueTTS" as "Blue TTS")."""
    bare = _MN_RE.sub("", unicodedata.normalize("NFD", run))
    return _CAPS_TAIL_RE.sub(" ", bare)


def tag_latin_runs(text: str, lang: str) -> str:
    """``tagLatinRuns``: in Hebrew text each run of Latin-script words goes in
    ``<en>...</en>``; existing spans and stray tags are left alone."""
    if canonical_lang(lang) != "he":
        return text

    def tag(t: str) -> str:
        return _LATIN_RUN_RE.sub(lambda m: f"<en>{english_run(m.group(0))}</en>", t)

    out: List[str] = []
    last = 0
    for m in _SPAN_OR_TAG_RE.finditer(text):
        out.append(tag(text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(tag(text[last:]))
    return "".join(out)


# NOT the site's (an addition for the bot): in Hebrew, English, German, Spanish and
# Italian text an e-mail address is replaced by its spoken English reading inside
# <en> ("test 1 2 3 at gmail dot com"), digits one by one. Read as written, Hebrew
# cut the address at the "@" (a bare "@" is not in the vocab, a pad id) and polyg2p
# read "john.doe99@" as "ʤˈɑːn. dˈoʊ nˈaɪnti nˈaɪn", whose "." then split the chunk
# in the middle of the address. Russian keeps the site's own e-mail reading.
_BOT_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+])(?<![A-Za-z0-9]-)[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9])")
_DIGIT_EDGE_RE = re.compile(r"(?<=[0-9])(?=[0-9A-Za-z])|(?<=[A-Za-z])(?=[0-9])")
EMAIL_LANGS = ("he",) + POLY_LANGS


def spoken_email(email: str) -> str:
    return _DIGIT_EDGE_RE.sub(" ", email_to_spoken_english(email))


def _outside_spans(text: str, f: Callable[[str], str]) -> str:
    out: List[str] = []
    last = 0
    for m in _SPAN_OR_TAG_RE.finditer(text):
        out.append(f(text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(f(text[last:]))
    return "".join(out)


def tag_emails(text: str, lang: str) -> str:
    if canonical_lang(lang) not in EMAIL_LANGS:
        return text
    return _outside_spans(text, lambda t: _BOT_EMAIL_RE.sub(lambda e: f"<en>{spoken_email(e.group(0))}</en>", t))


# NOT the site's (an addition for the bot): a numbered list written on one line in
# Hebrew ("1. קמח 2. סוכר 3. ביצים") is put one item a line. heb-tts-normalizer
# drops a list number at the start of a line (as it drops a "-" bullet), but read
# the later numbers inline, each glued to the item before it ("קמח שתיים. סוכר
# שלוש."). Only a run numbered 1, 2, 3... from the first marker is touched.
_HE_LIST_MARK_RE = re.compile(r"(?:^|(?<=[ \t]))([0-9]{1,2})\.[ \t]+(?=[א-ת])", re.M)


def break_inline_lists(text: str, lang: str) -> str:
    if canonical_lang(lang) != "he":
        return text
    marks = list(_HE_LIST_MARK_RE.finditer(text))
    if len(marks) < 2 or [int(m.group(1)) for m in marks] != list(range(1, len(marks) + 1)):
        return text
    out, last = [], 0
    for m in marks:
        before = text[last:m.start()].rstrip(" \t")
        out.append(before)
        if before and not before.endswith("\n"):
            out.append("\n")
        last = m.start()
    out.append(text[last:])
    return "".join(out)


# NOT the site's (an addition for the bot): in English, German, Spanish and Italian
# text a phone number is read digit by digit, a short pause between its groups
# ("555-123-4567" as "5 5 5, 1 2 3, 4 5 6 7"); polyg2p read it as three cardinals
# ("five hundred fifty five, one hundred twenty three, four thousand ..."). Hebrew's
# normaliser already reads phone numbers digit by digit; Russian keeps the site's.
# A number is a phone number when it has 7 to 15 digits in groups split by "-",
# spaces or "( )" and starts with "+", "(" or "0" or has three groups or more; a
# year range ("2020-2024") and a thousands group under nine digits ("1 000 000")
# are not.
_PHONE_RE = re.compile(
    r"(?<![\w+.,/:-])(\+[ ]?)?(?:\([0-9]{1,5}\)[ -]?|[0-9]{1,5}[ -])(?:\([0-9]{1,5}\)[ -]?|[0-9]{1,5}[ -]){0,5}"
    r"[0-9]{2,8}(?![\w/:-]|[.,][0-9])")
PLUS_WORDS = {"en": "plus", "de": "plus", "es": "más", "it": "più"}


def _spell_phone(m: "re.Match", lang: str) -> str:
    got = _phone_groups(m.group(0))   # the 7-15 digit rules; "+44 (0)20": the (0) is dropped
    if got is None:
        return m.group(0)
    plus, groups = got
    spoken = ", ".join(" ".join(g) for g in groups)
    return f"{PLUS_WORDS[lang]} {spoken}" if plus else spoken


def spell_phone_numbers(text: str, lang: str) -> str:
    code = canonical_lang(lang)
    if code not in POLY_LANGS:
        return text
    return _outside_spans(text, lambda t: _PHONE_RE.sub(lambda m: _spell_phone(m, code), t))


# ── prepareTextForSynthesis (text_norm.py), for Russian ────────────────────────

PERCENT_WORD_RU = "процентов"
PERCENT_WORD_EN = "percent"
RATIO_WORD_RU = "к"
RATIO_WORD_EN = "to"
PLUS_WORD_RU = "плюс"


def _split_keep(pattern: "re.Pattern", text: str) -> List[Tuple[str, bool]]:
    parts: List[Tuple[str, bool]] = []
    last = 0
    for m in pattern.finditer(text):
        parts.append((text[last:m.start()], False))
        parts.append((m.group(0), True))
        last = m.end()
    parts.append((text[last:], False))
    return parts


def _mark_slow(inner: str) -> str:
    return f"【{inner}】"


def _maybe_slow(inner: str, inside_en: bool) -> str:
    return inner if inside_en else _mark_slow(inner)


_EN_SPAN_RE = re.compile(r"(?i)<en>[\s\S]*?</en>")


def _map_en_spans(text: str, lang: str, f: Callable[[str, str, bool], str]) -> str:
    out = []
    for part, is_en in _split_keep(_EN_SPAN_RE, text):
        if is_en:
            out.append(f"<en>{f(part[4:-5], 'en', True)}</en>")
        else:
            out.append(f(part, lang, False))
    return "".join(out)


def _spoken_number(value: float, lang: str, is_float: bool) -> Optional[str]:
    """Russian cardinals; None where the site's num2words would give a spelling
    this port does not carry (English inside an <en> span of Russian text)."""
    if value != value or value in (float("inf"), float("-inf")) or not (0.0 <= value < 1e15):
        return None
    if lang == "ru":
        return ru_cardinal(value, is_float)
    return None


def _spoken_digits(digits: str, lang: str) -> str:
    words = []
    for d in digits:
        if "0" <= d <= "9":
            w = _spoken_number(float(int(d)), lang, False)
            if w:
                words.append(w)
    return " ".join(words)


def _normalize_repeated_punctuation(text: str) -> str:
    text = text.replace("…", ",")
    text = re.sub(r"(?<![0-9])\.{2,}(?![0-9])", ",", text)
    text = re.sub(r"!+", "!", text)
    text = re.sub(r"\?+", "?", text)
    text = re.sub(rf",(?:{JS_S}*,)+", ",", text)
    text = re.sub(rf"{JS_S}*[,;:]+{JS_S}*(?=[.!?])", "", text)
    return re.sub(rf"(?<=[.!?]){JS_S}*[,;:]+{JS_S}*", " ", text)


def _anymore(m: "re.Match") -> str:
    first = m.group(0)[0]
    return "Any more" if first.lower() != first else "any more"


def _normalize_common_text(text: str) -> str:
    text = re.sub(rf"(^|{JS_S})#{{1,6}}{JS_S}*", r"\1", text)
    text = re.sub(rf"{JS_S}*[(\[{{]{JS_S}*", ", ", text)
    text = re.sub(rf"{JS_S}*[)\]}}]{JS_S}*", ", ", text)
    text = _normalize_repeated_punctuation(text)
    return re.sub(rf"(?i)(?<![{PY_W}])anymore(?![{PY_W}])", _anymore, text)


def _expand_dialogue_quotes(text: str) -> str:
    text = re.sub(rf"(?<={JS_NS}){JS_S}*[\"“„”]{JS_S}*\Z", ".", text, count=1)
    text = re.sub(rf"{JS_S}*:?{JS_S}*[\"“„”]{JS_S}*(?={JS_NS})", ", ", text)
    return re.sub(rf"(?<={JS_NS}){JS_S}*[\"“„”]", ", ", text)


def email_to_spoken_english(email: str) -> str:
    """``emailToSpokenEnglish``."""
    local, _, domain = email.partition("@")
    local = re.sub(r"[._]+", " dot ", local)
    local = re.sub(r"-+", " dash ", local)
    local = re.sub(r"\++", " plus ", local)

    def spell(label: str) -> str:
        n = len(label.encode("utf-16-le")) // 2
        if 0 < n <= 2 and re.fullmatch(r"\p{L}+", label):
            return " ".join(label)
        return label

    parts = [spell(p) for p in domain.split(".") if p]
    return js_trim(js_collapse_spaces(f"{local} at {' dot '.join(parts)}"))


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _expand_emails(text: str, lang: str) -> str:
    def f(seg: str, _l: str, inside_en: bool) -> str:
        if inside_en:
            return seg
        return _EMAIL_RE.sub(lambda m: f"<en>{email_to_spoken_english(m.group(0))}</en>", seg)

    return _map_en_spans(text, lang, f)


def _should_spell_alphanumeric_token(token: str) -> bool:
    if not token or "@" in token:
        return False
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-_/]*", token):
        return False
    letters = sum(1 for c in token if c.isascii() and c.isalpha())
    digits = sum(1 for c in token if "0" <= c <= "9")
    if letters == 0 or digits == 0:
        return False
    if letters < 2 and digits < 2:
        return False
    return sum(1 for c in token if c not in "-_/") >= 3


def _spell_alphanumeric_code(code: str, lang: str) -> str:
    letters: List[str] = []
    groups: List[str] = []
    for seg in re.split(r"[-_/]+", code):
        if not seg:
            continue
        letters.extend(c.upper() for c in seg if c.isascii() and c.isalpha())
        d = "".join(c for c in seg if "0" <= c <= "9")
        if d:
            groups.append(d)
    digit_parts = [p for p in (_spoken_digits(g, lang) for g in groups) if p]
    if not letters and not digit_parts:
        return ""
    letters_block = f"<en>{' '.join(letters)}</en>" if letters else ""
    digits_block = " , ".join(digit_parts)
    if digits_block:
        digits_block += " ."
    return _mark_slow(" ".join(b for b in (letters_block, digits_block) if b))


_ALNUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)*(?![A-Za-z0-9])")


def _expand_alphanumeric_codes(text: str, lang: str) -> str:
    def f(seg: str, l: str, inside_en: bool) -> str:
        if inside_en:
            return seg

        def repl(m: "re.Match") -> str:
            token = m.group(0)
            if not _should_spell_alphanumeric_token(token):
                return token
            return _spell_alphanumeric_code(token, l) or token

        return _ALNUM_TOKEN_RE.sub(repl, seg)

    return _map_en_spans(text, lang, f)


_LIST_MARKER_RE = re.compile(rf"(?<![0-9/])([0-9]{{1,2}})\.{JS_S}+(?=[֐-׿A-Za-z\"'(<])")


def _expand_list_markers(text: str, lang: str) -> str:
    def f(seg: str, l: str, inside_en: bool) -> str:
        if inside_en:
            return seg

        def repl(m: "re.Match") -> str:
            word = _spoken_number(float(m.group(1)), l, False)
            return f"{word}. " if word is not None else m.group(0)

        return _LIST_MARKER_RE.sub(repl, seg)

    return _map_en_spans(text, lang, f)


def _expand_plus_sign(text: str, lang: str) -> str:
    def f(seg: str, l: str, inside_en: bool) -> str:
        if inside_en:
            return seg
        word = PLUS_WORD_RU if l == "ru" else "plus"
        return re.sub(rf"{JS_S}+\+{JS_S}+", f" {word} ", seg)

    return _map_en_spans(text, lang, f)


_TIME_RE = re.compile(r"(?<![0-9])([01]?[0-9]|2[0-3]):([0-5][0-9])(?![0-9])")


def _expand_times(text: str, lang: str) -> str:
    def f(seg: str, l: str, inside_en: bool) -> str:
        def repl(m: "re.Match") -> str:
            hour = _spoken_number(float(m.group(1)), l, False)
            if hour is None:
                return m.group(0)
            mi = float(m.group(2))
            if mi == 0.0:
                return _maybe_slow(hour, inside_en)
            minute = _spoken_number(mi, l, False)
            if minute is None:
                return m.group(0)
            return _maybe_slow(f"{hour} {minute}", inside_en)

        return _TIME_RE.sub(repl, seg)

    return _map_en_spans(text, lang, f)


_DATE_RE = re.compile(r"(?<![0-9])([0-3]?[0-9])[/.]([01]?[0-9])[/.]([0-9]{2}|[0-9]{4})(?![0-9])")


def _expand_dates(text: str, lang: str) -> str:
    def f(seg: str, l: str, inside_en: bool) -> str:
        def repl(m: "re.Match") -> str:
            day, month = float(m.group(1)), float(m.group(2))
            if not (1.0 <= day <= 31.0 and 1.0 <= month <= 12.0):
                return m.group(0)
            year = float(m.group(3))
            if len(m.group(3)) == 2:
                year += 2000.0 if year < 70.0 else 1900.0
            year_word = _spoken_number(year, l, False)
            if year_word is None:
                return m.group(0)
            if l == "ru":
                day_word = _spoken_number(day, "ru", False) or ""
                month_word = _spoken_number(month, "ru", False) or ""
                return _maybe_slow(f"{day_word} {month_word} {year_word}", inside_en)
            return m.group(0)

        return _DATE_RE.sub(repl, seg)

    return _map_en_spans(text, lang, f)


def _expand_percent_symbols(text: str, lang: str) -> str:
    def f(seg: str, l: str, _inside_en: bool) -> str:
        word = PERCENT_WORD_RU if l == "ru" else PERCENT_WORD_EN
        seg = re.sub(rf"([0-9]+(?:[.,][0-9]+)?){JS_S}*%", lambda m: f"{m.group(1)} {word}", seg)
        return seg.replace("%", f" {word} ")

    return _map_en_spans(text, lang, f)


_RATIO_RE = re.compile(rf"(?<![0-9])([0-9]+){JS_S}*:{JS_S}*([0-9]+)(?![0-9])")


def _expand_ratios(text: str, lang: str) -> str:
    def f(seg: str, l: str, _inside_en: bool) -> str:
        word = RATIO_WORD_RU if l == "ru" else RATIO_WORD_EN
        return _RATIO_RE.sub(lambda m: f"{m.group(1)} {word} {m.group(2)}", seg)

    return _map_en_spans(text, lang, f)


_PROTECTED_RE = re.compile(r"(?i)<en>[\s\S]*?</en>|【[^】]*】")
_GROUPED_RE = re.compile(rf"(?<![{PY_W}.,])[0-9]{{1,3}}(?:,[0-9]{{3}})+(?![{PY_W}.,])")
_NUMBER_RE = re.compile(rf"(?<![{PY_W}])[0-9]+(?:[.,][0-9]+)?(?![{PY_W}])")


def _parse_float(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _expand_numbers(text: str, lang: str) -> str:
    out = []
    for part, protected in _split_keep(_PROTECTED_RE, text):
        if protected:
            out.append(part)
            continue

        def grouped(m: "re.Match") -> str:
            w = _spoken_number(_parse_float(m.group(0).replace(",", "")), lang, False)
            return w if w else m.group(0)

        def number(m: "re.Match") -> str:
            raw = m.group(0)
            is_float = "." in raw or "," in raw
            w = _spoken_number(_parse_float(raw.replace(",", ".", 1)), lang, is_float)
            return w if w else raw

        out.append(_NUMBER_RE.sub(number, _GROUPED_RE.sub(grouped, part)))
    return "".join(out)


def strip_silent_separator_tokens(text: str) -> str:
    """``stripSilentSeparatorTokens``: dashes between scripts and stand-alone dashes
    and colons become spaces."""
    text = re.sub(r"(?<=[֐-׿])[-–—‑]+(?=[A-Za-z0-9])", " ", text)
    text = re.sub(r"(?<=[A-Za-z0-9])[-–—‑]+(?=[֐-׿])", " ", text)
    text = re.sub(rf"(?<![A-Za-z]){JS_S}*[-–—‑]+{JS_S}*(?![A-Za-z])", " ", text)
    text = re.sub(rf"(?<![0-9]){JS_S}*:+{JS_S}*(?![0-9])", " ", text)
    return js_trim(js_collapse_spaces(text))


def prepare_text_for_synthesis_ru(text: str) -> str:
    """``prepareTextForSynthesis(text, 'ru')``; slow spans marked with 【…】."""
    lang = "ru"
    text = re.sub(rf"{JS_S}*\[[^\]]*\]{JS_S}*", " ", text)
    text = strip_emoji(text)
    text = _normalize_common_text(text)
    text = _expand_dialogue_quotes(text)
    text = _expand_emails(text, lang)
    text = _expand_alphanumeric_codes(text, lang)
    text = _expand_list_markers(text, lang)
    text = _expand_plus_sign(text, lang)
    text = _expand_times(text, lang)
    text = _expand_dates(text, lang)
    text = _expand_percent_symbols(text, lang)
    text = _expand_ratios(text, lang)
    text = _expand_numbers(text, lang)
    return strip_silent_separator_tokens(text)


# ── num2words, Russian (lang_RU.py, nominative cardinals) ─────────────────────

_RU_ONES = [["ноль"], ["один", "одна"], ["два", "две"], ["три", "три"], ["четыре", "четыре"],
            ["пять"], ["шесть"], ["семь"], ["восемь"], ["девять"]]
_RU_TENS = ["десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
            "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать"]
_RU_TWENTIES = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят",
                "семьдесят", "восемьдесят", "девяносто"]
_RU_HUNDREDS = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот",
                "семьсот", "восемьсот", "девятьсот"]
_RU_THOUSAND_STEMS = ["миллион", "миллиард", "триллион", "квадриллион"]
_RU_BITNESS = [("десятая", "десятых"), ("сотая", "сотых"), ("тысячная", "тысячных"),
               ("десятитысячная", "десятитысячных"), ("стотысячная", "стотысячных"),
               ("миллионная", "миллионных"), ("десятимиллионная", "десятимиллионных"),
               ("стомиллионная", "стомиллионных"), ("миллиардная", "миллиардных")]


def _ru_pluralize(n: int, forms: Sequence[str]) -> str:
    if 11 <= n % 100 <= 14:
        return forms[2]
    r = n % 10
    if r == 1:
        return forms[0]
    if 2 <= r <= 4:
        return forms[1]
    return forms[2]


def _ru_thousand_forms(i: int) -> List[str]:
    if i == 1:
        return ["тысяча", "тысячи", "тысяч"]
    stem = _RU_THOUSAND_STEMS[i - 2]
    return [stem, stem + "а", stem + "ов"]


def _split_by_3(n: int) -> List[int]:
    s = str(n)
    if len(s) <= 3:
        return [n]
    out = []
    start = len(s) % 3
    if start:
        out.append(int(s[:start]))
    for i in range(start, len(s), 3):
        out.append(int(s[i:i + 3]))
    return out


def ru_int(n: int, feminine: bool = False) -> str:
    if n == 0:
        return "ноль"
    words: List[str] = []
    chunks = _split_by_3(n)
    i = len(chunks)
    for x in chunks:
        i -= 1
        if x == 0:
            continue
        ones, tens, hundreds = x % 10, (x // 10) % 10, (x // 100) % 10
        if hundreds > 0:
            words.append(_RU_HUNDREDS[hundreds])
        if tens > 1:
            words.append(_RU_TWENTIES[tens])
        if tens == 1:
            words.append(_RU_TENS[ones])
        elif ones > 0:
            fem = True if i == 1 else (feminine if i == 0 else False)
            forms = _RU_ONES[ones]
            words.append(forms[1] if fem and len(forms) > 1 else forms[0])
        if i > 0:
            words.append(_ru_pluralize(x, _ru_thousand_forms(i)))
    return " ".join(words)


def _js_number_string(value: float) -> str:
    """JavaScript's String(number) for the magnitudes reached here."""
    if value == int(value):
        return str(int(value))
    return repr(value)


def ru_cardinal(value: float, is_float: bool) -> Optional[str]:
    n = _js_number_string(value)
    if is_float and "." not in n:
        n += ".0"
    if "." not in n:
        return ru_int(int(n), False)
    left, right = n.split(".", 1)
    if not right or len(right) > len(_RU_BITNESS) or not right.isdigit():
        return None
    unit, units = _RU_BITNESS[len(right) - 1]
    l = int(left)
    bit = unit if right.endswith("1") and not right.endswith("11") else units
    return f"{ru_int(l, True)} {_ru_pluralize(l, ['целая', 'целых', 'целых'])} {ru_int(int(right), True)} {bit}"


# ── splitSentences, ChunkPacker (sentence mode) ────────────────────────────────

_ABBREVIATIONS = ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Ph.D.", "etc.", "e.g.",
                  "i.e.", "vs.", "Inc.", "Ltd.", "Co.", "Corp.", "St.", "Ave.", "Blvd.")
_PY_WORD_CHAR_RE = re.compile(rf"[{PY_W}]")


def is_py_word_char(c: str) -> bool:
    return bool(c) and _PY_WORD_CHAR_RE.fullmatch(c) is not None


def _ends_with_abbreviation(before: str) -> bool:
    for a in _ABBREVIATIONS:
        if before.endswith(a):
            return True
    n = len(before)
    return (n >= 2 and before[-1] == "." and "A" <= before[-2] <= "Z"
            and (n == 2 or not is_py_word_char(before[-3])))


def split_sentences(text: str) -> List[str]:
    """``splitSentences``: break after ``.``, ``!`` or ``?`` and the whitespace after it,
    except after the abbreviations."""
    chars = js_trim(text)
    out: List[str] = []
    start = 0
    i = 0
    n = len(chars)
    while i < n:
        if (i > 0 and is_js_space(chars[i]) and chars[i - 1] in ".!?"
                and not _ends_with_abbreviation(chars[:i])):
            out.append(chars[start:i])
            j = i
            while j < n and is_js_space(chars[j]):
                j += 1
            start = j
            i = j
            continue
        i += 1
    out.append(chars[start:])
    return [s for s in out if s]


def _words(s: str) -> int:
    return len([w for w in re.split(JS_S, s) if w])


def tag_code(lang: str) -> str:
    """The letters of a language code as the tags spell them: ``en-US`` is ``en``."""
    head = lang.lower().split("-")[0]
    return "".join(c for c in head if "a" <= c <= "z")


def tagged_length(ipa: str, lang: str) -> int:
    """``taggedLength``: the ids ``encodeTagged`` gives ``ipa``, without a vocab."""
    code = tag_code(lang)
    return len(normalize_ipa(strip_lang_tags(ipa), code)) + 2 * len(code) + 5


_PARAGRAPH_RE = re.compile(rf"\n{JS_S}*\n+")


class ChunkPacker:
    """``ChunkPacker`` in sentence mode: one sentence a chunk; a sentence of fewer than
    FRAGMENT_WORDS words joins the next one when both fit; a sentence too long alone
    is cut as ``chunk_text`` cuts it."""

    def __init__(self, lang: str, max_ids: int = MAX_CHUNK_TOKENS):
        self.lang = lang
        self.max_ids = max_ids
        self.current = ""

    def fits(self, s: str) -> bool:
        return len(s) <= MAX_CHUNK_CHARS and tagged_length(s, self.lang) <= self.max_ids

    def cut(self, s: str) -> List[str]:
        out: List[str] = []
        cps = js_trim(s)
        while cps and not self.fits(cps):
            lo = len(cps) // 4

            def last(marks: str, floor: int) -> Optional[int]:
                for k in range(len(cps) - 1, floor, -1):
                    if cps[k] not in marks:
                        continue
                    n = k if cps[k] == " " else k + 1
                    if self.fits(cps[:n]):
                        return n
                return None

            # NOT the site's (an addition for the bot): a ",;:" past the first
            # CUT_MIN_CHARS is tried before a space in the last three quarters. The
            # site cut "... בשעה עשר | וחצי בבוקר" at a space when the sentence's
            # commas sat in its first quarter, a pause in the middle of a phrase.
            found = None
            for marks, floor in ((CUT_MARKS, lo), (CUT_MARKS, min(lo, CUT_MIN_CHARS)), (" ", lo),
                                 (CUT_MARKS, 0), (" ", 0)):
                found = last(marks, floor)
                if found is not None:
                    break
            if found is None:
                n = len(cps) - 1
                while n > 1 and not self.fits(cps[:n]):
                    n -= 1
                found = max(n, 1)
            piece = js_trim(cps[:found])
            if piece:
                out.append(piece)
            cps = js_trim(cps[found:])
        rest = js_trim(cps)
        if rest:
            out.append(rest)
        return out

    def pieces(self, sentence: str) -> List[str]:
        return [sentence] if self.fits(sentence) else self.cut(sentence)

    def add(self, phonemes: str) -> List[str]:
        done: List[str] = []
        paragraphs = [p for p in (js_trim(x) for x in _PARAGRAPH_RE.split(js_trim(phonemes))) if p]
        for i, paragraph in enumerate(paragraphs):
            if i > 0 and self.current:
                done.append(js_trim(self.current))
                self.current = ""
            for sentence in split_sentences(paragraph):
                pieces = self.pieces(sentence)
                for piece in pieces:
                    joined = piece if not self.current else f"{self.current} {piece}"
                    if self.current and not self.fits(joined):
                        done.append(js_trim(self.current))
                        self.current = piece
                    else:
                        self.current = joined
                    fragment = len(pieces) == 1 and _words(self.current) < FRAGMENT_WORDS
                    if not fragment:
                        done.append(js_trim(self.current))
                        self.current = ""
        return done

    def end(self) -> List[str]:
        rest = js_trim(self.current)
        self.current = ""
        return [rest] if rest else []


def pack_chunks(units: Sequence[str], lang: str, max_ids: int = MAX_CHUNK_TOKENS) -> List[str]:
    packer = ChunkPacker(lang, max_ids)
    chunks: List[str] = []
    for unit in units:
        chunks.extend(packer.add(unit))
    chunks.extend(packer.end())
    return chunks


# ── encodeTagged ───────────────────────────────────────────────────────────────

def encode_tagged(ipa: str, lang: str, char_to_id: dict, pad_id: int = 0,
                  tag: Tuple[str, str, str] = ("<", ">", "/")) -> List[int]:
    """``encodeTagged``: ids of ``<code>``, the normalised phonemes and ``</code>``.
    Inline routing tags are dropped; an unknown symbol becomes the pad id."""
    code = tag_code(lang)
    if not code:
        raise ValueError(f"invalid language: {lang}")
    o, c, s = tag
    text = normalize_ipa(strip_lang_tags(ipa), code)
    head = [char_to_id[o]] + [char_to_id[ch] for ch in code] + [char_to_id[c]]
    tail = [char_to_id[o], char_to_id[s]] + [char_to_id[ch] for ch in code] + [char_to_id[c]]
    return head + [char_to_id.get(ch, pad_id) for ch in text] + tail


# ── G2P ────────────────────────────────────────────────────────────────────────

# renikud_onnx._NIQQUD_RE / the site's NIKUD_RE.
_NIKUD_RE = re.compile(r"[֑-ֽֿׁ-ׂׄ-ׇׅ]")

# ── Hebrew points (niqqud) are read, not stripped ──────────────────────────────
# Text with points goes to RenikudPlus with niqqud="use": every vowel sign, dagesh
# qal and shin/sin dot becomes a hard constraint on the exact-MAP decode
# (renikud_onnx.parse_niqqud). On top of that, phonikud's extra marks, which
# renikud_onnx 0.6.0 parses as marks but ignores (see ``parse_points``):
#   U+05AB hatama (ole)  - stress falls on this letter's syllable
#   U+05BD meteg         - vocal shva: the shva is read /e/
#   U+05AF nikud haser   - the letter is silent
#   "|" prefix bar       - after a prefix letter (וְ|הַ|יֶּלֶד); וכלב with shva -> /e/
# Text without points takes the old path unchanged (byte-identical output).

HATAMA = "֫"
METEG = "ֽ"
NIKUD_HASER = "֯"
PREFIX_BAR = "|"
_NONE = "∅"
_DAGESH = "ּ"
_SHIN_DOT = "ׁ"
_SIN_DOT = "ׂ"
_SHEVA = "ְ"
_QAMATS = "ָ"
_HATAF_QAMATS = "ֳ"
_HOLAM_HASER_FOR_VAV = "ֺ"
#: renikud_onnx._POINT_VOWELS: vowel sign -> the vowel labels it admits.
_POINT_VOWELS = {
    "ַ": ("a",), "ֲ": ("a",),                    # patah, hataf patah
    "ָ": ("a", "o"),                                  # qamats (qatan is /o/)
    "ׇ": ("o",), "ֳ": ("o",),                    # qamats qatan, hataf qamats
    "ֶ": ("e",), "ֵ": ("e",), "ֱ": ("e",),  # segol, tsere, hataf segol
    "ִ": ("i",),                                      # hiriq
    "ֹ": ("o",), "ֺ": ("o",),                    # holam, holam haser for vav
    "ֻ": ("u",),                                      # qubuts
    "ְ": (_NONE, "e"),                                # shva (nah / na)
}
_DAGESH_HARD = {"ב": "b", "כ": "k", "ך": "k", "פ": "p", "ף": "p"}
_DAGESH_SOFT = {"ב": "v", "כ": "χ", "ך": "χ", "פ": "f", "ף": "f"}
#: phonikud mark_vocal_shva: a prefix letter (marked "|") with shva is /e/.
_PREFIX_SHVA_LETTERS = "וכלב"


def _is_heb_letter(ch: str) -> bool:
    return "א" <= ch <= "ת"


def parse_points(text: str):
    """renikud_onnx.parse_niqqud, plus phonikud's marks. Input must be NFD.

    Returns ``(bare, constraints)``: ``constraints[i] = (consonants, vowels,
    stressed)`` for index ``i`` of ``bare``: the label tuples (or None) the decode
    may pick, and whether the letter carries its word's stress. On text without
    the extra marks, (consonants, vowels) are upstream parse_niqqud's except for
    rules 5b, 7 and 8. The additions:

    1. hatama U+05AB: ``stressed``. It follows the vowel: from a holam-male or
       shuruk vav, a hiriq/tsere-male yod or a silent final alef/he (any letter
       left with consonant (∅,) and vowel (∅,) or none) to the adjacent letter
       before in the word; from a nikud-haser letter to the adjacent letter after.
    2. meteg U+05BD: vowels ("e",) when the letter has no vowel sign or its signs
       admit /e/ (shva); ignored next to any other vowel (classical ga'ya).
    3. "|" right after a letter that carries a mark and right before a Hebrew
       letter is removed from ``bare``. When that letter starts its word, is one
       of וכלב and has shva: vowels ("e",).
    4. nikud haser U+05AF: consonants and vowels (∅,).
    5. vav: (a) with holam haser for vav (U+05BA) as its only sign it is the
       consonant: ("v",) / ("o",). (b) with holam (U+05B9) as its only sign, right
       after a letter of the same word that has a vowel sign of its own, likewise
       ("v",) / ("o",) (upstream: ∅ / o, e.g. מִצְוֹת).
    6. qamats right before a letter with hataf qamats: ("o",) (צָהֳרַיִם).
    7. a bare vav in a pointed word is the consonant ("v", "w") only right after
       a letter that has a vowel sign (upstream: any bare vav). After a bare letter
       it may be that letter's vowel in partially pointed text (שָׁלום: upstream
       reads ʃalˈovm).
    8. a yod with shva (U+05B0), with or without dagesh, is the consonant:
       ("j",) (וְיְהִי, בַּיְת). Its vowels stay shva's (∅, e).

    Only vowel signs make a word "pointed" (upstream), and a letter whose only mark
    is the hatama counts as unmarked for the unmarked-letter rules.
    """
    bare: List[str] = []
    letters: List[list] = []  # [bare index, letter, marks, prefix bar]
    n = len(text)
    for pos, ch in enumerate(text):
        attached = bool(letters) and letters[-1][0] == len(bare) - 1
        if _NIKUD_RE.match(ch):
            if attached:
                letters[-1][2].append(ch)
            continue
        if (ch == PREFIX_BAR and attached and letters[-1][2] and pos + 1 < n
                and _is_heb_letter(text[pos + 1])):
            letters[-1][3] = True
            continue
        if _is_heb_letter(ch):
            letters.append([len(bare), ch, [], False])
        bare.append(ch)

    word_of: List[int] = []
    word = 0
    for ch in bare:
        if ch.isspace():
            word += 1
        word_of.append(word)
    word_pointed = {word_of[rec[0]] for rec in letters
                    if any(m in _POINT_VOWELS for m in rec[2])}

    def neighbour(rec_i: int, step: int):
        """The letter right before/after (adjacent in ``bare``, same word)."""
        j = rec_i + step
        if 0 <= j < len(letters) and letters[j][0] == letters[rec_i][0] + step \
                and word_of[letters[j][0]] == word_of[letters[rec_i][0]]:
            return letters[j]
        return None

    cons: dict = {}
    vows: dict = {}
    hatama: dict = {}  # bare index -> record index
    mater: List[Tuple[int, str]] = []
    for rec_i, (idx, letter, marks, prefix) in enumerate(letters):
        signs = [m for m in marks if m in _POINT_VOWELS]
        dagesh = _DAGESH in marks
        if HATAMA in marks:
            hatama[idx] = rec_i
        if NIKUD_HASER in marks:
            cons[idx], vows[idx] = (_NONE,), (_NONE,)
            continue

        if letter == "ש":
            if _SHIN_DOT in marks:
                cons[idx] = ("ʃ",)
            elif _SIN_DOT in marks:
                cons[idx] = ("s",)
        elif letter == "ה" and dagesh:
            cons[idx] = ("h",)  # mapiq
        elif letter in _DAGESH_HARD:
            if dagesh:
                cons[idx] = (_DAGESH_HARD[letter],)
            elif signs:
                cons[idx] = (_DAGESH_SOFT[letter],)
        elif letter == "י" and _SHEVA in signs:
            cons[idx] = ("j",)  # rule 8: a yod with shva is the consonant

        if letter == "ו" and not signs and dagesh:
            mater.append((rec_i, "u"))  # shuruk
            continue
        if letter == "ו" and signs == [_HOLAM_HASER_FOR_VAV]:
            cons[idx], vows[idx] = ("v",), ("o",)
            continue
        if letter == "ו" and len(signs) == 1 and _POINT_VOWELS[signs[0]] == ("o",):
            prev = neighbour(rec_i, -1)
            if prev is not None and any(m in _POINT_VOWELS for m in prev[2]):
                cons[idx], vows[idx] = ("v",), ("o",)
            else:
                mater.append((rec_i, "o"))  # holam male
            continue
        if signs:
            allowed = set(_POINT_VOWELS[signs[0]])
            for sign in signs[1:]:
                allowed &= set(_POINT_VOWELS[sign])
            if allowed:
                vows[idx] = tuple(sorted(allowed))
        if METEG in marks and (not signs or "e" in vows.get(idx, ())):
            vows[idx] = ("e",)
        if prefix and letter in _PREFIX_SHVA_LETTERS and _SHEVA in signs \
                and (rec_i == 0 or word_of[letters[rec_i - 1][0]] != word_of[idx]):
            vows[idx] = ("e",)
        if _QAMATS in signs:
            nxt = neighbour(rec_i, 1)
            if nxt is not None and _HATAF_QAMATS in nxt[2]:
                vows[idx] = ("o",)

    # Unmarked letters inside a pointed word (upstream).
    for rec_i, (idx, letter, marks, _p) in enumerate(letters):
        if any(m != HATAMA for m in marks) or word_of[idx] not in word_pointed:
            continue
        prev = letters[rec_i - 1] if rec_i else None
        nxt = letters[rec_i + 1] if rec_i + 1 < len(letters) else None
        same_word = nxt is not None and word_of[nxt[0]] == word_of[idx]
        if letter == "ו":
            # Only after a letter with a vowel sign of its own: after a bare one
            # the vav may be that letter's vowel in partial pointing (שָׁלום).
            if prev is not None and prev[0] == idx - 1 \
                    and any(m in _POINT_VOWELS for m in prev[2]):
                cons[idx] = ("v", "w")
        elif letter == "י" and prev is not None and prev[0] == idx - 1 \
                and vows.get(prev[0]) in (("i",), ("e",)):
            cons[idx], vows[idx] = (_NONE,), (_NONE,)  # hiriq / tsere male
        elif letter in ("א", "ה") and not same_word:
            cons[idx] = (_NONE,)  # silent word-final alef / he

    # Matres lectionis: the vowel goes back onto the letter before (upstream).
    for rec_i, quality in mater:
        idx = letters[rec_i][0]
        prev = letters[rec_i - 1] if rec_i else None
        if prev is not None and prev[0] == idx - 1 and prev[0] not in vows:
            vows[prev[0]] = (quality,)
            vows[idx] = (_NONE,)
        else:
            vows[idx] = (quality,)
        cons[idx] = (_NONE,)

    # The stress goes where the vowel is.
    stress: set = set()
    for idx, rec_i in hatama.items():
        if NIKUD_HASER in letters[rec_i][2]:
            nxt = neighbour(rec_i, 1)
            if nxt is None:
                continue
            idx, rec_i = nxt[0], rec_i + 1
        if cons.get(idx) == (_NONE,) and vows.get(idx, (_NONE,)) == (_NONE,):
            prev = neighbour(rec_i, -1)
            if prev is not None:
                idx = prev[0]
        stress.add(idx)

    constraints = {
        idx: (cons.get(idx), vows.get(idx), idx in stress)
        for idx in set(cons) | set(vows) | stress
    }
    return "".join(bare), constraints


def _read_input_points(self, normalized: str, niqqud: Optional[str]):
    """G2P._read_input with ``parse_points`` in place of parse_niqqud."""
    mode = self.niqqud if niqqud is None else niqqud
    if mode != "use":
        return type(self)._read_input(self, normalized, niqqud)
    return parse_points(normalized)


def _exact_map_points(self, offsets, text, consonant_logits, vowel_logits, stress_logits,
                      constraints=None):
    """G2P._exact_map, also honouring ``stressed`` (the hatama) in the constraints.

    With no stressed letter it is upstream's _exact_map exactly. Otherwise, in each
    word (``\\S+``) with a stressed letter that can take a stressed reading (its
    best stressed energy > NEG/2), the stress goes to the best such letter (largest
    stressed-minus-unstressed gain); when none can, the word falls back to
    upstream's choice over all its letters.
    """
    import renikud_onnx as rk

    pairs = None if constraints is None else {i: c[:2] for i, c in constraints.items()}
    pins = {i for i, c in (constraints or {}).items() if len(c) > 2 and c[2]}
    if not pins:
        return type(self)._exact_map(self, offsets, text, consonant_logits, vowel_logits,
                                     stress_logits, constraints=pairs)
    NEG = rk.NEG
    cond_c = rk._softmax(consonant_logits) if self._cond_softmax else rk._onehot(
        consonant_logits.argmax(-1), consonant_logits.shape[-1])
    base_v = vowel_logits - cond_c @ self._wv_c
    cond_v = rk._softmax(vowel_logits) if self._cond_softmax else rk._onehot(
        vowel_logits.argmax(-1), vowel_logits.shape[-1])
    base_s = stress_logits - cond_c @ self._ws_c - cond_v @ self._ws_v
    logc = rk._log_softmax(consonant_logits)
    logv = rk._log_softmax(base_v[:, None, :] + self._wv_c[None, :, :])
    logs = rk._log_softmax(base_s[:, None, None, :] + self._ws_c[None, :, None, :]
                           + self._ws_v[None, None, :, :])
    E = logc[:, :, None, None] + logv[:, :, :, None] + logs

    for t, (start, end) in enumerate(offsets):
        if end - start == 1 and rk._is_hebrew(text[start:end]):
            E[t, self._forbidden[ord(text[start]) - rk.ALEF_ORD]] = NEG

    char_to_tok = {start: t for t, (start, end) in enumerate(offsets) if end - start == 1}
    for idx, (cons, vows) in pairs.items():
        t = char_to_tok.get(idx)
        if t is None:
            continue
        saved = E[t].copy()
        if cons is not None:
            keep = [self._consonant_ids[c] for c in cons if c in self._consonant_ids]
            block = np.ones(E.shape[1], dtype=bool)
            block[keep] = False
            E[t, block] = NEG
        if vows is not None:
            keep = [self._vowel_ids[v] for v in vows if v in self._vowel_ids]
            block = np.ones(E.shape[2], dtype=bool)
            block[keep] = False
            E[t, :, block] = NEG
        if E[t].max() < NEG / 2:
            E[t] = saved

    E[:, :, 0, 1] = NEG
    S, C, V = E.shape[:3]
    flat_u = E[:, :, :, 0].reshape(S, C * V)
    flat_s = E[:, :, :, 1].reshape(S, C * V)
    arg_u, arg_s = flat_u.argmax(-1), flat_s.argmax(-1)
    best_u = flat_u[np.arange(S), arg_u]
    best_s = flat_s[np.arange(S), arg_s]
    gain = best_s - best_u

    char_tok = {start: t for t, (start, end) in enumerate(offsets)
                if end - start == 1 and rk._is_hebrew(text[start:end])}
    pinned_toks = {char_tok[i] for i in pins if i in char_tok}
    stressed: set = set()
    for m in re.finditer(r"\S+", text):
        toks = [char_tok[i] for i in range(m.start(), m.end()) if i in char_tok]
        cands = [t for t in toks if best_s[t] > NEG / 2]
        pinned = [t for t in cands if t in pinned_toks]
        if pinned:
            cands = pinned
        if cands:
            stressed.add(max(cands, key=lambda t: gain[t]))

    flat = np.where(np.isin(np.arange(S), list(stressed)), arg_s, arg_u)
    return flat // V, flat % V, stressed


def reads_points(g2p: Any) -> bool:
    """Teach a renikud_onnx.G2P (or a wrapper exposing it as ``__wrapped__``) the
    marks of ``parse_points`` under niqqud="use"; strip mode is untouched. False
    for anything else (a test double), and the caller strips the points."""
    base = getattr(g2p, "__wrapped__", g2p)
    if getattr(base, "_blue_reads_points", False):
        return True
    if not all(hasattr(base, a) for a in ("_exact_map", "_read_input", "_wv_c", "niqqud")):
        return False
    import types
    base._read_input = types.MethodType(_read_input_points, base)
    base._exact_map = types.MethodType(_exact_map_points, base)
    base._blue_reads_points = True
    return True
# ── bot text rules, round 2 (NOT the site's) ───────────────────────────────────
# Additions for the bot, from the post-launch issue list (tests/golden/cases.jsonl
# pins every one of them for every port). They run on the raw text, outside inline
# spans, before prepareText (``normalize_before``), and on the prepared text after
# it (``normalize_after``). The site and blue-rs adopt them from the golden file.

# Bidi marks and isolates, zero-width spaces/joiners outside emoji, word joiners,
# the BOM and the soft hyphen are removed; C0 controls other than tab/newline/CR
# and DEL become a space.
_INVISIBLE_RE = re.compile(r"[­​-‏‪-‮⁠-⁤⁦-⁩﻿]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def strip_invisible(text: str) -> str:
    return _CONTROL_RE.sub(" ", _INVISIBLE_RE.sub("", text))


def _sub_outside(pattern: "re.Pattern", repl: Any, text: str) -> str:
    return _outside_spans(text, lambda t: pattern.sub(repl, t))


_HE_DIGITS = ["אפס", "אחת", "שתיים", "שלוש", "ארבע", "חמש", "שש", "שבע", "שמונה", "תשע"]
MINUS_WORDS = {"he": "מינוס", "en": "minus", "de": "minus", "es": "menos", "it": "meno", "ru": "минус"}
POINT_WORDS = {"he": "נקודה", "en": "point", "de": "Punkt", "es": "punto", "it": "punto", "ru": "точка"}
RANGE_WORDS = {"he": "עד", "en": "to", "de": "bis", "es": "a", "it": "a", "ru": "до"}
RATIO_WORDS = {"he": "ל-", "en": "to", "de": "zu", "es": "a", "it": "a"}
MATH_WORDS = {
    "he": {"+": "פלוס", "−": "מינוס", "×": "כפול", "÷": "חלקי", "=": "שווה"},
    "en": {"+": "plus", "−": "minus", "×": "times", "÷": "divided by", "=": "equals"},
    "de": {"+": "plus", "−": "minus", "×": "mal", "÷": "geteilt durch", "=": "gleich"},
    "es": {"+": "más", "−": "menos", "×": "por", "÷": "entre", "=": "igual a"},
    "it": {"+": "più", "−": "meno", "×": "per", "÷": "diviso", "=": "uguale a"},
    "ru": {"+": "плюс", "−": "минус", "×": "умножить на", "÷": "разделить на", "=": "равно"},
}


def _spaced_digits(s: str) -> str:
    return " ".join(c for c in s if c.isdigit())


# Arithmetic between numbers: "2 + 2 = 4", "3 × 4", "8 ÷ 2", "5 − 3" (U+2212).
_MATH_RE = re.compile(r"(?<=\d)[ \t]*([+=×÷−])[ \t]*(?=[\d(−])")


def expand_math(text: str, lang: str) -> str:
    words = MATH_WORDS[lang]
    return _sub_outside(_MATH_RE, lambda m: f" {words[m.group(1)]} ", text)


# A minus sign glued to a number at a word start: "-5", "−5", "(-3".
_UNARY_MINUS_RE = re.compile(r"(?:(?<=^)|(?<=[\s(\[])|(?<=(?:^|\s)[והבלמשכ]{1,3}-))[-−](?=\d)", re.M)


def expand_unary_minus(text: str, lang: str) -> str:
    return _sub_outside(_UNARY_MINUS_RE, f"{MINUS_WORDS[lang]} ", text)


# Fractions with a one-digit numerator below a denominator of 2-10: "1/2", "3/4".
_FRACTION_RE = re.compile(r"(?<![\d/.,:])([1-9])/([1-9]|10)(?!\d|/|[.,:]\d)")
_EN_NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_EN_DEN = {2: "half", 3: "third", 4: "quarter", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth",
           9: "ninth", 10: "tenth"}
_DE_NUM = ["null", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"]
_DE_DEN = {2: "halb", 3: "Drittel", 4: "Viertel", 5: "Fünftel", 6: "Sechstel", 7: "Siebtel", 8: "Achtel",
           9: "Neuntel", 10: "Zehntel"}
_ES_NUM = ["cero", "un", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"]
_ES_DEN = {2: "medio", 3: "tercio", 4: "cuarto", 5: "quinto", 6: "sexto", 7: "séptimo", 8: "octavo",
           9: "noveno", 10: "décimo"}
_IT_NUM = ["zero", "un", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove"]
_IT_DEN = {2: ("mezzo", "mezzi"), 3: ("terzo", "terzi"), 4: ("quarto", "quarti"), 5: ("quinto", "quinti"),
           6: ("sesto", "sesti"), 7: ("settimo", "settimi"), 8: ("ottavo", "ottavi"), 9: ("nono", "noni"),
           10: ("decimo", "decimi")}
_RU_NUM_F = ["ноль", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_RU_DEN = {2: ("вторая", "вторых"), 3: ("третья", "третьих"), 4: ("четвёртая", "четвёртых"),
           5: ("пятая", "пятых"), 6: ("шестая", "шестых"), 7: ("седьмая", "седьмых"), 8: ("восьмая", "восьмых"),
           9: ("девятая", "девятых"), 10: ("десятая", "десятых")}
_HE_FRACTIONS = {(1, 2): "חצי", (1, 3): "שליש", (2, 3): "שני שלישים", (1, 4): "רבע", (3, 4): "שלושה רבעים"}


def fraction_words(n: int, d: int, lang: str) -> Optional[str]:
    if not 1 <= n < d <= 10:
        return None
    if lang == "he":
        return _HE_FRACTIONS.get((n, d), f"{n} חלקי {d}")
    if lang == "en":
        den = "quarter" if d == 4 else _EN_DEN[d]
        if n > 1:
            den = "halves" if d == 2 else den + "s"
        return f"{_EN_NUM[n]} {den}"
    if lang == "de":
        return "ein halb" if (n, d) == (1, 2) else f"{_DE_NUM[n]} {_DE_DEN[d]}"
    if lang == "es":
        return f"{_ES_NUM[n]} {_ES_DEN[d]}" + ("s" if n > 1 else "")
    if lang == "it":
        return f"{_IT_NUM[n]} {_IT_DEN[d][0 if n == 1 else 1]}"
    if lang == "ru":
        return f"{_RU_NUM_F[n]} {_RU_DEN[d][0 if n == 1 else 1]}"
    return None


def expand_fractions(text: str, lang: str) -> str:
    def repl(m: "re.Match") -> str:
        return fraction_words(int(m.group(1)), int(m.group(2)), lang) or m.group(0)
    return _sub_outside(_FRACTION_RE, repl, text)


# Scores and ratios with a one-digit right side ("3:1"); a time has two-digit minutes.
_SCORE_RE = re.compile(r"(?<![\d:.,])(\d{1,2})[ \t]*:[ \t]*(\d)(?![\d:])")


def expand_scores(text: str, lang: str) -> str:
    word = RATIO_WORDS[lang]
    if lang == "he":
        return _sub_outside(_SCORE_RE, lambda m: f"{m.group(1)} ל-{m.group(2)}", text)
    return _sub_outside(_SCORE_RE, lambda m: f"{m.group(1)} {word} {m.group(2)}", text)


# Dotted versions and addresses with three parts or more ("1.5.2", "192.168.1.1"),
# unless the parts read as a date (day <= 31, month <= 12, year of 2 or 4 digits).
_VERSION_RE = re.compile(r"(?<![\d.,])\d+(?:\.\d+){2,}(?![\d]|\.\d)")


def _looks_like_date(parts: List[str]) -> bool:
    return (len(parts) == 3 and 1 <= int(parts[0]) <= 31 and 1 <= int(parts[1]) <= 12
            and len(parts[2]) in (2, 4))


def expand_versions(text: str, lang: str) -> str:
    def repl(m: "re.Match") -> str:
        parts = m.group(0).split(".")
        if _looks_like_date(parts):
            return m.group(0)
        return f" {POINT_WORDS[lang]} ".join(parts)
    return _sub_outside(_VERSION_RE, repl, text)


# Time ranges "14:30-16:00" (any dash).
_TIME_RANGE_RE = re.compile(r"(?<![\d:])(\d{1,2}:\d{2})[ \t]*[-–—][ \t]*(\d{1,2}:\d{2})(?![\d:])")


def expand_time_ranges(text: str, lang: str) -> str:
    return _sub_outside(_TIME_RANGE_RE, lambda m: f"{m.group(1)} {RANGE_WORDS[lang]} {m.group(2)}", text)


# Number ranges "10-20", "10–20", "2020-2024" (en/de/es/it; heb-tts-normalizer
# reads them itself).
_NUM_RANGE_RE = re.compile(r"(?<![\d+\-–]|\d[.,:/]|\d[ \t])(\d{1,4})[ \t]*[-–][ \t]*(\d{1,4})(?!\d|[.,:/]\d|[ \t]?[-–]\d)")


def expand_number_ranges(text: str, lang: str) -> str:
    return _sub_outside(_NUM_RANGE_RE, lambda m: f"{m.group(1)} {RANGE_WORDS[lang]} {m.group(2)}", text)


# ISO dates "2026-11-15" (not he: heb-tts-normalizer reads them).
_ISO_DATE_RE = re.compile(r"(?<![\d.\-/])(\d{4})-(\d{2})-(\d{2})(?![\d\-])")
_EN_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
              "October", "November", "December"]


def expand_iso_dates(text: str, lang: str) -> str:
    def repl(m: "re.Match") -> str:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= mo <= 12 and 1 <= d <= 31):
            return m.group(0)
        if lang == "en":
            return f"{_EN_MONTHS[mo - 1]} {d}, {y}"
        if lang in ("de", "ru"):
            return f"{d:02d}.{mo:02d}.{y}"
        return f"{d}/{mo}/{y}"
    return _sub_outside(_ISO_DATE_RE, repl, text)


# Hebrew day/month without a year ("21/11"): heb-tts-normalizer leaves it as is.
_HE_MONTHS = ["ינואר", "פברואר", "מרץ", "אפריל", "מאי", "יוני", "יולי", "אוגוסט", "ספטמבר", "אוקטובר",
              "נובמבר", "דצמבר"]
_DAY_MONTH_RE = re.compile(r"(?<![\d/.,:])(\d{1,2})/(\d{1,2})(?![\d/]|[.,]\d)")


def expand_he_day_month(text: str) -> str:
    def repl(m: "re.Match") -> str:
        d, mo = int(m.group(1)), int(m.group(2))
        if not (1 <= d <= 31 and 1 <= mo <= 12):
            return m.group(0)
        return f"{d} ב{_HE_MONTHS[mo - 1]}"
    return _sub_outside(_DAY_MONTH_RE, repl, text)


# Degrees "25°C", "25 °F", "30°" (not he: heb-tts-normalizer reads them).
_DEGREES_RE = re.compile(r"(\d+(?:[.,]\d+)?)[ \t]?°[ \t]?([CF](?![A-Za-z]))?")


def _is_one(num: str) -> bool:
    return num in ("1",)


def _ru_count_form(num: str, forms: Sequence[str]) -> str:
    if "," in num or "." in num:
        return forms[1]
    return _ru_pluralize(int(num), forms)


def expand_degrees(text: str, lang: str) -> str:
    def repl(m: "re.Match") -> str:
        num, scale = m.group(1), m.group(2)
        one = _is_one(num)
        if lang == "en":
            unit = "degree" if one else "degrees"
            name = {"C": " Celsius", "F": " Fahrenheit"}.get(scale or "", "")
        elif lang == "de":
            unit, name = "Grad", {"C": " Celsius", "F": " Fahrenheit"}.get(scale or "", "")
        elif lang == "es":
            unit = "grado" if one else "grados"
            name = {"C": " Celsius", "F": " Fahrenheit"}.get(scale or "", "")
        elif lang == "it":
            unit = "grado" if one else "gradi"
            name = {"C": " Celsius", "F": " Fahrenheit"}.get(scale or "", "")
        else:
            unit = _ru_count_form(num, ("градус", "градуса", "градусов"))
            name = {"C": " Цельсия", "F": " по Фаренгейту"}.get(scale or "", "")
        return f"{num} {unit}{name}"
    return _sub_outside(_DEGREES_RE, repl, text)


# Units after a number (not he: heb-tts-normalizer reads them). (singular, plural)
_UNITS = {
    "en": {"km/h": ("kilometer per hour", "kilometers per hour"), "km": ("kilometer", "kilometers"),
           "kg": ("kilogram", "kilograms"), "cm": ("centimeter", "centimeters"),
           "mm": ("millimeter", "millimeters"), "mg": ("milligram", "milligrams"),
           "ml": ("milliliter", "milliliters"), "m": ("meter", "meters"), "g": ("gram", "grams"),
           "l": ("liter", "liters")},
    "de": {"km/h": ("Kilometer pro Stunde",) * 2, "km": ("Kilometer",) * 2, "kg": ("Kilogramm",) * 2,
           "cm": ("Zentimeter",) * 2, "mm": ("Millimeter",) * 2, "mg": ("Milligramm",) * 2,
           "ml": ("Milliliter",) * 2, "m": ("Meter",) * 2, "g": ("Gramm",) * 2, "l": ("Liter",) * 2},
    "es": {"km/h": ("kilómetro por hora", "kilómetros por hora"), "km": ("kilómetro", "kilómetros"),
           "kg": ("kilogramo", "kilogramos"), "cm": ("centímetro", "centímetros"),
           "mm": ("milímetro", "milímetros"), "mg": ("miligramo", "miligramos"),
           "ml": ("mililitro", "mililitros"), "m": ("metro", "metros"), "g": ("gramo", "gramos"),
           "l": ("litro", "litros")},
    "it": {"km/h": ("chilometro orario", "chilometri orari"), "km": ("chilometro", "chilometri"),
           "kg": ("chilogrammo", "chilogrammi"), "cm": ("centimetro", "centimetri"),
           "mm": ("millimetro", "millimetri"), "mg": ("milligrammo", "milligrammi"),
           "ml": ("millilitro", "millilitri"), "m": ("metro", "metri"), "g": ("grammo", "grammi"),
           "l": ("litro", "litri")},
}
_RU_UNITS = {"км/ч": ("километр в час", "километра в час", "километров в час"),
             "км": ("километр", "километра", "километров"), "кг": ("килограмм", "килограмма", "килограммов"),
             "см": ("сантиметр", "сантиметра", "сантиметров"), "мм": ("миллиметр", "миллиметра", "миллиметров"),
             "мг": ("миллиграмм", "миллиграмма", "миллиграммов"), "мл": ("миллилитр", "миллилитра", "миллилитров"),
             "м": ("метр", "метра", "метров"), "л": ("литр", "литра", "литров")}
_UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)?)[ \t]?(km/h|km|kg|cm|mm|mg|ml|m|g|l)(?![\w/])")
_RU_UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)?)[ \t]?(км/ч|км|кг|см|мм|мг|мл|м|л)(?![\w/])")


def expand_units(text: str, lang: str) -> str:
    if lang == "ru":
        return _sub_outside(_RU_UNIT_RE, lambda m: f"{m.group(1)} {_ru_count_form(m.group(1), _RU_UNITS[m.group(2)])}",
                            text)
    table = _UNITS[lang]
    return _sub_outside(_UNIT_RE, lambda m: f"{m.group(1)} {table[m.group(2)][0 if _is_one(m.group(1)) else 1]}",
                        text)


# Russian currency: "₽100", "100 ₽", "$5", "€5", "£5" -> the amount, then its word.
_RU_CURRENCY = {"₽": ("рубль", "рубля", "рублей"), "$": ("доллар", "доллара", "долларов"),
                "€": ("евро", "евро", "евро"), "£": ("фунт", "фунта", "фунтов")}
_RU_CUR_BEFORE_RE = re.compile(r"([₽$€£])[ \t]?(\d+(?:[.,]\d+)?)")
_RU_CUR_AFTER_RE = re.compile(r"(\d+(?:[.,]\d+)?)[ \t]?([₽$€£])")


def expand_ru_currency(text: str) -> str:
    text = _sub_outside(_RU_CUR_BEFORE_RE,
                        lambda m: f"{m.group(2)} {_ru_count_form(m.group(2), _RU_CURRENCY[m.group(1)])}", text)
    return _sub_outside(_RU_CUR_AFTER_RE,
                        lambda m: f"{m.group(1)} {_ru_count_form(m.group(1), _RU_CURRENCY[m.group(2)])}", text)


# Russian ordinals ("3-й", "5-го", "1990-х"), dates ("15.11.2026") and years
# ("в 2024 году", "2024 г.").
_RU_ORD_STEM = {
    "один": "перв", "два": "втор", "три": "трет", "четыре": "четвёрт", "пять": "пят", "шесть": "шест",
    "семь": "седьм", "восемь": "восьм", "девять": "девят", "десять": "десят", "одиннадцать": "одиннадцат",
    "двенадцать": "двенадцат", "тринадцать": "тринадцат", "четырнадцать": "четырнадцат",
    "пятнадцать": "пятнадцат", "шестнадцать": "шестнадцат", "семнадцать": "семнадцат",
    "восемнадцать": "восемнадцат", "девятнадцать": "девятнадцат", "двадцать": "двадцат",
    "тридцать": "тридцат", "сорок": "сороков", "пятьдесят": "пятидесят", "шестьдесят": "шестидесят",
    "семьдесят": "семидесят", "восемьдесят": "восьмидесят", "девяносто": "девяност", "сто": "сот",
    "двести": "двухсот", "триста": "трёхсот", "четыреста": "четырёхсот", "пятьсот": "пятисот",
    "шестьсот": "шестисот", "семьсот": "семисот", "восемьсот": "восьмисот", "девятьсот": "девятисот",
    "тысяча": "тысячн", "тысячи": "тысячн", "тысяч": "тысячн",
}
_RU_STRESSED = {"втор", "шест", "седьм", "восьм", "сороков"}
_RU_ORD_CASE = {"й": "m", "ый": "m", "ий": "m", "ой": "m", "я": "f", "ая": "f", "е": "n", "ое": "n",
                "го": "g", "ого": "g", "му": "d", "ому": "d", "м": "p", "ом": "p", "х": "x", "ых": "x",
                "ю": "a", "ую": "a", "ми": "i", "ыми": "i", "ым": "s"}
_RU_ORD_END = {"m": "ый", "f": "ая", "n": "ое", "g": "ого", "d": "ому", "p": "ом", "x": "ых", "a": "ую",
               "i": "ыми", "s": "ым"}
_RU_ORD_END_3 = {"m": "ий", "f": "ья", "n": "ье", "g": "ьего", "d": "ьему", "p": "ьем", "x": "ьих", "a": "ью",
                 "i": "ьими", "s": "ьим"}
_RU_THOUSANDS_PREFIX = {1: "", 2: "двух", 3: "трёх", 4: "четырёх", 5: "пяти"}


def ru_ordinal(n: int, case: str) -> Optional[str]:
    """Russian ordinal of ``n`` in ``case`` (m f n g d p x a i s, see _RU_ORD_CASE),
    or None where this port has no form (0, or a round thousand above 5000)."""
    if n <= 0 or n >= 10 ** 6:
        return None
    if n % 1000 == 0:
        k = n // 1000
        if k not in _RU_THOUSANDS_PREFIX:
            return None
        return _RU_THOUSANDS_PREFIX[k] + "тысячн" + _RU_ORD_END[case]
    words = ru_int(n).split()
    if words[:2] == ["одна", "тысяча"]:
        words = words[1:]
    stem = _RU_ORD_STEM[words[-1]]
    if stem == "трет":
        end = _RU_ORD_END_3[case]
    elif case == "m" and stem in _RU_STRESSED:
        end = "ой"
    else:
        end = _RU_ORD_END[case]
    return " ".join(words[:-1] + [stem + end])


_RU_MONTHS_GEN = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября",
                  "октября", "ноября", "декабря"]
_RU_DATE_RE = re.compile(r"(?<![\d.,])(\d{1,2})\.(\d{1,2})\.(\d{4}|\d{2})(?![\d]|\.\d)(?:[ \t]?(?:г\.|года))?")
_RU_YEAR_RE = re.compile(r"(?<![\w.,])(\d{4})[ \t](годах|годов|году|года|годом|год|г\.)(?!\w)")


def expand_ru_ordinals_dates(text: str) -> str:
    def date(m: "re.Match") -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (1 <= d <= 31 and 1 <= mo <= 12):
            return m.group(0)
        year = int(y) if len(y) == 4 else 2000 + int(y)
        return f"{ru_ordinal(d, 'n')} {_RU_MONTHS_GEN[mo - 1]} {ru_ordinal(year, 'g')} года"

    def year(m: "re.Match") -> str:
        n, word = int(m.group(1)), m.group(2)
        before = m.string[:m.start()]
        if word == "г.":
            prep = bool(re.search(r"(?:^|\s)[вВ]\s*$", before))
            word = "году" if prep else "года"
        case = {"году": "p", "года": "g", "годом": "s", "год": "m", "годах": "x", "годов": "x"}[word]
        o = ru_ordinal(n, case)
        return f"{o} {word}" if o else m.group(0)

    def ordinal(m: "re.Match") -> str:
        o = ru_ordinal(int(m.group(1)), _RU_ORD_CASE[m.group(2)])
        return o if o else m.group(1)

    text = _sub_outside(_RU_DATE_RE, date, text)
    text = _sub_outside(_RU_YEAR_RE, year, text)
    # only a hyphenated suffix makes an ordinal ("3-й", "5-го", "1990-х")
    text = _outside_spans(text, lambda t: re.sub(
        r"(?<![\d.,])(\d{1,6})[-‑](ыми|ого|ому|ый|ий|ой|ая|ое|ых|ую|ым|го|му|ми|й|я|е|м|х|ю)(?![\w])",
        ordinal, t))
    return text


# Russian thousands written with spaces ("1 500", "1 000 000") are one number.
_RU_SPACED_THOUSANDS_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:[   ]\d{3})+(?![\d]|[.,]\d)")


def join_spaced_thousands(text: str) -> str:
    return _sub_outside(_RU_SPACED_THOUSANDS_RE, lambda m: re.sub(r"[   ]", "", m.group(0)), text)


# A number with leading zeros ("007") is read digit by digit (he, ru).
_LEADING_ZERO_RE = re.compile(r"(?<![\d.,:/\-+])0\d+(?!\d|[.,:/]\d|[\-–]\d)")


def spell_leading_zeros(text: str) -> str:
    return _sub_outside(_LEADING_ZERO_RE, lambda m: _spaced_digits(m.group(0)), text)


# Digits glued to Latin letters ("1.5x", "5km", "3D") get a space (he, ru):
# heb-tts-normalizer read "1.5x" as "חמשx".
_DIGIT_LATIN_RE = re.compile(r"(?<=\d)(?=[A-Za-z])")


def split_digits_from_latin(text: str) -> str:
    return _sub_outside(_DIGIT_LATIN_RE, " ", text)


# Hebrew: "1" after a masculine label noun is "אחד" ("פרק 1" as "פרק אחד"; the
# normaliser said "פרק אחת"). 2 and up keep the normaliser's counting form.
_HE_MASC_LABEL_RE = re.compile(
    r"(?<=(?:^|[\s(\"'])[והבלמש]{0,2}(?:פרק|עמוד|סעיף|שלב|חדר|תרגיל|שיעור|פסוק|ערוץ|אוטובוס|קו|רציף|שער|"
    r"חלק|כרך|דגם|ספר|מקום|טור|סיבוב|משחק|מספר)[ \t])1(?!\d|[.,:/]\d|%)", re.M)


def he_masculine_one(text: str) -> str:
    return _sub_outside(_HE_MASC_LABEL_RE, "אחד", text)


# Hebrew postal codes ("מיקוד 6100101") are read digit by digit.
_HE_POSTAL_RE = re.compile(r"(?<=מיקוד:?[ \t])(\d{5,7})(?!\d)")


def he_postal_codes(text: str) -> str:
    return _sub_outside(_HE_POSTAL_RE, lambda m: _spaced_digits(m.group(1)), text)


# Card numbers (four groups of four) are read digit by digit, group by group.
_CARD_RE = re.compile(r"(?<![\d\-])\d{4}([ \-])\d{4}\1\d{4}\1\d{4}(?![\d\-])")


def spell_cards(text: str, lang: str) -> str:
    def repl(m: "re.Match") -> str:
        groups = re.findall(r"\d{4}", m.group(0))
        if lang == "he":
            return ", ".join(" ".join(_HE_DIGITS[int(c)] for c in g) for g in groups)
        return ", ".join(" ".join(g) for g in groups)
    return _sub_outside(_CARD_RE, repl, text)


# Handles: "@name" is read as the name, "#tag" as the tag.
_MENTION_RE = re.compile(r"(?<![\w@.])@([A-Za-z0-9_]{2,})(?![\w@])")
_HASHTAG_RE = re.compile(r"(?<![\w&#])#(?=\p{L})")


def strip_handles(text: str) -> str:
    return _sub_outside(_HASHTAG_RE, "", _sub_outside(_MENTION_RE, lambda m: m.group(1), text))


# URLs: "https://www.example.co.il/path?x=1" as "w w w dot example dot co dot i l
# slash path" in English (scheme, query and fragment dropped, digits one by one).
_URL_TLDS = r"(?:com|org|net|io|ai|co|il|ru|de|es|it|uk|fr|eu|info|app|dev|me|tv|edu|gov)"
_URL_RE = re.compile(
    r"(?<![\w@./])(?:(?:https?://|www\.)[^\s<>]+|[A-Za-z0-9][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)*\."
    + _URL_TLDS + r"(?:\.[a-z]{2})?(?:/[^\s<>]*)?)(?![\w@])", re.I)
_URL_TRAIL_RE = re.compile(r"[.,;:!?)\]}»\"'”’]+$")


def spoken_url(url: str) -> str:
    url = re.sub(r"(?i)^https?://", "", url)
    url = re.split(r"[?#]", url, maxsplit=1)[0].rstrip("/")
    host, _, path = url.partition("/")

    def spell(label: str) -> str:
        if label.lower() == "www":
            return "w w w"
        if 0 < len(label) <= 2 and re.fullmatch(r"\p{L}+", label):
            return " ".join(label)
        return label.replace("-", " dash ")

    words = " dot ".join(spell(p) for p in host.split(".") if p)
    for seg in (s for s in path.split("/") if s):
        seg = re.sub(r"[._]+", " dot ", seg)
        seg = re.sub(r"-+", " dash ", seg)
        words += f" slash {seg}"
    words = _DIGIT_EDGE_RE.sub(" ", js_trim(js_collapse_spaces(words)))
    # digits as English words, so no later number rule (or heb-tts-normalizer) reads them
    return js_collapse_spaces(re.sub(r"[0-9]", lambda d: f" {_EN_NUM[int(d.group(0))]} ", words)).strip()


def tag_urls(text: str) -> str:
    def repl(m: "re.Match") -> str:
        url = m.group(0)
        trail = _URL_TRAIL_RE.search(url)
        tail = trail.group(0) if trail else ""
        url = url[:len(url) - len(tail)] if tail else url
        if "." not in url and not url.lower().startswith("http"):
            return m.group(0)
        spoken = spoken_url(url)
        return f"<en>{spoken}</en>{tail}" if spoken else tail
    return _sub_outside(_URL_RE, repl, text)


# Hebrew and Russian phone numbers (the en/de/es/it ones are read after
# prepareText by spell_phone_numbers): Hebrew digit by digit, Russian group by
# group as the language reads them ("плюс 7, 495, 123, 45, 67"; a group with a
# leading zero digit by digit).
def _phone_groups(raw: str) -> Optional[Tuple[bool, List[str]]]:
    plus, paren = raw.startswith("+"), "(" in raw
    if plus:
        raw = re.sub(r"\(0\)[ -]?", "", raw)   # "+44 (0)20": the trunk 0 is not dialled
    groups = re.findall(r"[0-9]+", raw)
    digits = sum(len(g) for g in groups)
    if not 7 <= digits <= 15:
        return None
    if not (plus or paren or len(groups) >= 3 or groups[0].startswith("0")):
        return None
    if not plus and not paren and "-" not in raw and digits < 9 and len(groups[0]) <= 3 \
            and all(len(g) == 3 for g in groups[1:]):
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw.strip()):
        return None
    return plus, groups


def spell_he_ru_phones(text: str, lang: str) -> str:
    def repl(m: "re.Match") -> str:
        got = _phone_groups(m.group(0))
        if got is None:
            return m.group(0)
        plus, groups = got
        if lang == "he":
            spoken = ", ".join(" ".join(_HE_DIGITS[int(c)] for c in g) for g in groups)
            return f"פלוס {spoken}" if plus else spoken
        parts = [_spaced_digits(g) if g.startswith("0") and len(g) > 1 else g for g in groups]
        spoken = ", ".join(parts)
        return f"{PLUS_WORD_RU} {spoken}" if plus else spoken
    return _sub_outside(_PHONE_RE, repl, text)


# Russian: a word glued to a code ("BlueV3") keeps the word; only the code part is
# spelled ("Blue" + "V 3"), where the site spelled "B L U E V 3".
_WORD_CODE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]?[a-z]{2,})([A-Z]{1,3})(\d+)(?![A-Za-z0-9])")


def split_word_codes(text: str) -> str:
    return _sub_outside(_WORD_CODE_RE, lambda m: f"{m.group(1)} {m.group(2)} {m.group(3)}", text)


_HE_PREFIX_HYPHEN_RE = re.compile(r"(?<=(?:^|[\s(])[והבלמשכ]{1,3})-(?=[א-ת])", re.M)

# Spanish / Italian ordinal indicators: "1.º", "2.ª", "3º" (U+00BA / U+00AA).
_ORD_IND_RE = re.compile(r"(?<![\d.,])(10|[1-9])\.?([ºª])")
_ES_ORD = ["primer", "segund", "tercer", "cuart", "quint", "sext", "séptim", "octav", "noven", "décim"]
_IT_ORD = ["prim", "second", "terz", "quart", "quint", "sest", "settim", "ottav", "non", "decim"]


def expand_ordinal_indicators(text: str, lang: str) -> str:
    stems = _ES_ORD if lang == "es" else _IT_ORD
    return _sub_outside(_ORD_IND_RE, lambda m: stems[int(m.group(1)) - 1] + ("o" if m.group(2) == "º" else "a"), text)


# English: "ext. 12" is "extension 12".
_EXT_RE = re.compile(r"\bext\.?[ \t]*(?=\d)", re.I)


# Markdown (what heb-tts-normalizer already drops for Hebrew) and list bullets:
# "**bold**", "__bold__", "*it*", "`code`", "[text](url)", "# heading", "• item".
_MD_LINK_RE = re.compile(r"\[([^\]\n]+)\]\([^)\s]*\)")
_MD_EMPH_RE = re.compile(r"(\*\*|__|`)(?=\S)([^\n]*?\S)\1")
_MD_ITALIC_RE = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]*?\S)\*(?![\w*])")
_MD_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.M)
_BULLET_RE = re.compile(r"^[ \t]*[•·▪◦●‣∙][ \t]*", re.M)


def strip_markdown(text: str) -> str:
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _MD_EMPH_RE.sub(r"\2", text)
    text = _MD_ITALIC_RE.sub(r"\1", text)
    text = _MD_HEADING_RE.sub("", text)
    return _BULLET_RE.sub("", text)


def per_span(text: str, lang: str, fn: Callable[[str, str], str]) -> str:
    """``fn(piece, lang)`` on the text outside inline spans and ``fn(inner, code)`` on
    each span's content in the span's own language; spans ``fn`` makes inside a span
    are kept flat ("<en>a </en><en>x at y</en>")."""
    out: List[str] = []
    last = 0
    for m in _INLINE_SPAN_RE.finditer(text):
        out.append(fn(text[last:m.start()], lang))
        last = m.end()
        try:
            code = model_lang(m.group(1))
        except ValueError:
            out.append(m.group(0))
            continue
        inner = fn(m.group(2), code)
        l2 = 0
        for m2 in _INLINE_SPAN_RE.finditer(inner):
            piece = inner[l2:m2.start()]
            out.append(f"<{m.group(1)}>{piece}</{m.group(1)}>" if piece.strip() else piece)
            out.append(m2.group(0))
            l2 = m2.end()
        tail = inner[l2:]
        out.append(f"<{m.group(1)}>{tail}</{m.group(1)}>" if tail.strip() else tail)
    out.append(fn(text[last:], lang))
    return "".join(out)


_HE_QUOTES_RE = re.compile(r"[„“”‟«»‹›]")
_CYRILLIC_RUN_RE = re.compile(r"[Ѐ-ӿ]+(?:[ \t\-]+[Ѐ-ӿ]+)*")


def normalize_before(text: str, lang: str) -> str:
    """The bot rules on the raw text (after the tags are flat), before prepareText."""
    text = _outside_spans(text, strip_markdown)
    text = tag_urls(text)
    text = strip_handles(text)
    if lang in POLY_LANGS:
        text = spell_phone_numbers(text, lang)
    text = expand_time_ranges(text, lang)
    text = expand_scores(text, lang) if lang != "ru" else text
    text = expand_versions(text, lang)
    text = expand_math(text, lang)
    text = expand_unary_minus(text, lang)
    text = expand_fractions(text, lang)
    text = spell_cards(text, lang)
    if lang == "he":
        text = text.replace("־", "-")   # maqaf: RenikudPlus passed it through (a pad id)
        text = spell_he_ru_phones(text, lang)
        text = expand_he_day_month(text)
        text = he_postal_codes(text)
        text = he_masculine_one(text)
        text = spell_leading_zeros(text)
        text = split_digits_from_latin(text)
        # a word put after a prefix hyphen ("ו-3/4" -> "ו-שלושה רבעים") is glued to it
        return _sub_outside(_HE_PREFIX_HYPHEN_RE, "", text)
    text = expand_iso_dates(text, lang)
    text = expand_degrees(text, lang)
    if lang == "ru":
        text = spell_he_ru_phones(text, lang)
        text = join_spaced_thousands(text)
        text = expand_ru_currency(text)
        text = expand_units(text, lang)
        text = expand_ru_ordinals_dates(text)
        text = split_word_codes(text)
        text = spell_leading_zeros(text)
        text = split_digits_from_latin(text)
        return text
    text = expand_number_ranges(text, lang)
    text = expand_units(text, lang)
    if lang in ("es", "it"):
        text = expand_ordinal_indicators(text, lang)
    if lang == "en":
        text = _sub_outside(_EXT_RE, "extension ", text)
    return text


_RU_SPACED_PERIOD_RE = re.compile(r"[ \t]+\.(?=[ \t]*[.!?…])")


def normalize_after(text: str, lang: str) -> str:
    """The bot rules on the prepared text."""
    if lang == "ru":
        return _RU_SPACED_PERIOD_RE.sub("", text)
    text = tag_emails(text, lang)
    if lang == "he":
        # typographic quotes reached RenikudPlus and came back as pad ids; Cyrillic in
        # Hebrew text is read by the Russian G2P (it went to RenikudPlus, pad ids)
        text = _outside_spans(text, lambda t: _HE_QUOTES_RE.sub("", t))
        text = _sub_outside(_CYRILLIC_RUN_RE, lambda m: f"<ru>{m.group(0)}</ru>", text)
    return text


# NOT the site's (an addition for the bot): Latin all-caps acronyms read as letters
# (``spell_acronyms``, run on the prepared text, outside every span and tag).
#
# polyg2p already spells a bare all-caps token with the language's own letter names
# (en "GPU" ʤˌiːpˌiːjˈuː, de ɡˌeːpˌeːˈuː, es xˌepˌeˈu, it ʤˌipˌiˈu; Latin inside
# Hebrew goes to English polyg2p) and knows which acronyms are said as words (en
# NASA, de NATO, es ONU, it RAI). Its English rule needs the capitals; its de/es/it
# rule is a pronounceability test. Neither is overridden for a bare token in those
# languages: overriding it would spell emphasis capitals ("VERY", "REALLY") and
# brands ("ASUS", "ZARA") that read right today. What this rule fixes:
#   1. dotted initialisms "U.S.A." "U.K." (read "jˈuː. ˈɛs. ɐ." and split as
#      sentences at every ".");
#   2. plurals and possessives "GPUs" "GPU's" "GPUs'" (en ʤˈuːz, es ɡpˈus);
#   3. Russian, whose G2P lower-cases Latin words ("GPU" read ʤˈuː, "ID" ˈɪd): every
#      token goes to English polyg2p in an <en> span; ≤3 letters forced to letters;
#   4. English function words that are acronyms: "US", "IT", and "AM" after a number;
#   5. acronyms said as words that English polyg2p spells: ``ACR_SAY_AS_WORD``;
#   6. the letters of a Russian code ("AB-123" -> "<en>A B</en>", "A" read as the
#      article ɐ) are joined the same way;
#   7. Hebrew: a lone capital "A" or "I" (English polyg2p reads them as the article
#      ɐ and the unstressed pronoun aɪ; every other single capital it already reads
#      as its stressed letter name, "B" bˈiː, "O" ˈoʊ) is the letter ("תשובה A",
#      "Plan A", "A, B"): "A" -> "Ay" (ˈeɪ), "I" -> "Eye" (ˈaɪ). Not when the next
#      thing after spaces/tabs is a Latin word of 2+ letters ("A Tale", "I love you"
#      stay English). Other languages keep the article and the pronoun.
# A sentence written mostly in capitals (``is_caps_text``) is not touched by 2-4.
# English letter names are forced by joining the letters with "-" ("G-P-U"):
# English polyg2p spells an all-caps word of at most 5 letters it does not know, and
# "G-P-U" is never a word it knows; longer runs go in near-equal groups of ≤5.
ACR_SAY_AS_WORD = ("COVID", "RAM", "ROM", "PIN", "SIM", "GIF")
ACR_WORDS = ("NASA", "NATO", "UNESCO", "UNICEF", "LASER", "RADAR", "FIFA", "IKEA") + ACR_SAY_AS_WORD
ACR_CODES = ("USD", "EUR", "GBP", "ILS", "NIS", "RUB", "CHF", "JPY", "CNY", "KB", "MB", "GB", "TB", "PB")
ACR_EN_FUNCTION = ("US", "IT")
_ACR_BEFORE = r"(?<![\p{L}\p{N}_])(?<![\p{L}\p{N}][.'’])(?<![A-Za-z0-9Ѐ-ӿ]-)"
_ACR_AFTER = r"(?![\p{L}\p{N}_])(?![.'’][\p{L}\p{N}])(?!-[A-Za-z0-9])"
_ACR_DOTTED_RE = re.compile(r"(?<![\p{L}\p{N}_.])((?:[A-Z]\.)+[A-Z])(\.)?(?![\p{L}\p{N}_])")
_ACR_DOT_KEEP_RE = re.compile(r"[ \t]*(?:\Z|\n)|[ \t]+\p{Lu}")
_ACR_TOKEN_RE = re.compile(_ACR_BEFORE + r"([A-Z]{2,})(s['’]|['’]s|s)?" + _ACR_AFTER)
_ACR_AFTER_NUMBER_RE = re.compile(r"\d[ \t]?\Z")
HE_LETTER_NAMES = {"A": "Ay", "I": "Eye"}
_HE_LONE_LETTER_RE = re.compile(_ACR_BEFORE + r"([AI])" + _ACR_AFTER + r"(?![ \t]+[A-Za-z]{2})")
_ACR_RU_CODE_RE = re.compile(r"<en>([A-Z](?: [A-Z])+)</en>")
_ACR_RU_SPAN_MARK_RE = re.compile(r"(<en>[^<]*)</en>([,;:]+)")
_ACR_RU_QUOTED_RE = re.compile(r"[«»„“”\"]?(<en>[^<]*</en>)[«»„“”\"]?")
_ACR_SENTENCE_SPLIT_RE = re.compile(r"((?<=[.!?…])[ \t]+|\n)")
_ACR_WORD_RE = re.compile(r"\p{L}+(?:['’\-]\p{L}+)*")
_ROMAN_RE = re.compile(r"(?=[MDCLXVI])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")
_RU_CENTURY_AFTER_RE = re.compile(r"[ \t]+(?:век|столети)", re.I)


def is_caps_text(sentence: str) -> bool:
    """A sentence written in capitals (shouting, a headline): at least three all-caps
    words (2+ letters, an upper-case letter, no lower-case one; any script), two of
    them of 4+ letters, and more than 2/3 of its words (runs of letters, any script and
    length) all-caps."""
    words = _ACR_WORD_RE.findall(sentence)
    caps = [w for w in words if len(re.findall(r"\p{L}", w)) >= 2
            and re.search(r"\p{Lu}", w) and not re.search(r"\p{Ll}", w)]
    long_caps = [w for w in caps if len(re.findall(r"\p{L}", w)) >= 4]
    return len(caps) >= 3 and len(long_caps) >= 2 and 3 * len(caps) > 2 * len(words)


def acronym_letters(letters: str) -> str:
    """English letter names, forced: "GPU" -> "G-P-U"; over 5 letters, near-equal groups
    of at most 5 (the first groups one longer), space-separated."""
    n = len(letters)
    groups = -(-n // 5)
    size, extra = divmod(n, groups)
    out, i = [], 0
    for g in range(groups):
        k = size + (1 if g < extra else 0)
        out.append("-".join(letters[i:i + k]))
        i += k
    return " ".join(out)


def acronym_plural(base: str) -> str:
    """English plural/possessive of an acronym: the last letter takes "'s", which polyg2p
    reads as that letter's plural ("GPUs" -> "G-P U's", ʤˌiːpˈiː jˈuːz). A lone "A" is
    the article ɐ, so "AIs" stays "A-I"."""
    if len(base) >= 3:
        return f"{acronym_letters(base[:-1])} {base[-1]}'s"
    if base[0] != "A":
        return f"{base[0]} {base[1]}'s"
    return acronym_letters(base)


def _is_roman_numeral(token: str, after: str) -> bool:
    if not _ROMAN_RE.fullmatch(token):
        return False
    return not re.search(r"[CDM]", token) or len(token) >= 3 or bool(_RU_CENTURY_AFTER_RE.match(after))


def spell_acronyms(text: str, lang: str) -> str:
    lang = canonical_lang(lang)
    english = lang in ("en", "he")

    def dotted(m: "re.Match") -> str:
        letters = m.group(1).replace(".", "")
        dot = "." if m.group(2) and _ACR_DOT_KEEP_RE.match(m.string, m.end()) else ""
        if lang == "ru":
            return f"<en>{acronym_letters(letters)}</en>{dot}"
        return (acronym_letters(letters) if english else letters) + dot

    def sentence(s: str) -> str:
        caps_text = is_caps_text(s)

        def token(m: "re.Match") -> str:
            base, suffix = m.group(1), m.group(2)
            if base in ACR_CODES:
                return m.group(0)
            if base in ACR_SAY_AS_WORD and english and not suffix:
                return base.capitalize()
            if caps_text or base in ACR_WORDS:
                return m.group(0)
            if suffix:
                if lang == "ru":
                    return f"<en>{acronym_plural(base)}</en>"
                if english:
                    return acronym_plural(base)
                return base if lang in ("es", "it") else m.group(0)
            if lang == "ru":
                if _is_roman_numeral(base, s[m.end():]):
                    return m.group(0)
                return f"<en>{acronym_letters(base) if len(base) <= 3 else base}</en>"
            if english and (base in ACR_EN_FUNCTION
                            or base == "AM" and _ACR_AFTER_NUMBER_RE.search(s[:m.start()])):
                return acronym_letters(base)
            return m.group(0)

        s = _ACR_TOKEN_RE.sub(token, s)
        if lang == "he":
            s = _HE_LONE_LETTER_RE.sub(lambda m: HE_LETTER_NAMES[m.group(1)], s)
        return s

    def piece(t: str) -> str:
        t = _ACR_DOTTED_RE.sub(dotted, t)
        parts = _ACR_SENTENCE_SPLIT_RE.split(t)
        t = "".join(p if k % 2 else sentence(p) for k, p in enumerate(parts))
        # ru: a ",;:" right after a new span goes inside it (the Russian G2P drops a
        # mark that starts its piece, so "GPU, мой" lost its comma)
        return _ACR_RU_SPAN_MARK_RE.sub(r"\1\2</en>", t) if lang == "ru" else t

    if lang == "ru":
        text = _ACR_RU_CODE_RE.sub(lambda m: f"<en>{acronym_letters(m.group(1).replace(' ', ''))}</en>", text)
        # a quote mark touching an <en> span was left as a segment of its own, and
        # "«" reached the model as a symbol (the Russian G2P drops it)
        return _ACR_RU_QUOTED_RE.sub(r"\1", _outside_spans(text, piece))
    return _outside_spans(text, piece)


_HEBREW_RE = re.compile(r"[֐-׿]")
_CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")
_ALNUM_RE = re.compile(r"[\p{L}\p{N}]")
_DOUBLE_QUOTES_RE = re.compile(r"[\"“”„]")
_BRACKETED_RE = re.compile(rf"{JS_S}*\[[^\]]*\]{JS_S}*")
_LANG_LIST_BLOCK_RE = re.compile(r"(?i)<lang_list\b[^>]*>[\s\S]*?</lang_list>")
_LANG_LIST_TAG_RE = re.compile(r"(?i)</?lang_list\b[^>]*>")
_ANY_TAG_RE = re.compile(r"</?[^>]+>")


@dataclass
class TextPlan:
    prepared: str
    phonemes: List[str]
    chunks: List[str]
    native: List[dict] = field(default_factory=list)


_IPA_LETTER_RE = re.compile(r"\p{L}")
_SPACE_BEFORE_MARK_RE = re.compile(r"[ \t]+([.,!?;:…])")

# NOT the site's: polyg2p's English model stops after about 20 letters of an
# unknown word ("Pneumonoultramicroscopicsilicovolcanoconiosis" came back as
# "nˌuːmˌɑːnəkˈɔːlɚsɪk"); a Latin word of 21+ letters is read in equal pieces of
# at most 14 letters.
_LONG_WORD_RE = re.compile(r"[A-Za-z]{21,}")


def split_long_words(text: str) -> str:
    def repl(m: "re.Match") -> str:
        w = m.group(0)
        n = -(-len(w) // 14)
        size = -(-len(w) // n)
        return " ".join(w[i:i + size] for i in range(0, len(w), size))
    return _LONG_WORD_RE.sub(repl, text)


def bot_prepare(text: str, lang: str) -> str:
    """The golden ``prepared`` stage: the bot rules around prepareText (no G2P)."""
    lang = model_lang(lang)
    raw = break_inline_lists(flatten_tags(strip_invisible(strip_pictographs(text))), lang)
    before = per_span(raw, lang, normalize_before)
    prepared = per_span(prepare_text(before, lang, protect_spans=True), lang, normalize_after)
    return spell_acronyms(prepared, lang)


class SiteFrontEnd:
    """The site's front end over raw text: prepareText, G2P, chunks.

    ``renikud``: a renikud_onnx.G2P (``phonemize(text)``); ``poly``: a polyg2p
    Phonemizer (``phonemize(text, lang)``). Either may be a callable factory, built
    on first use. ``native_override``: optional {(lang, input): output} answers for
    Hebrew/Russian G2P (parity tests, as the site harness answers them).
    """

    def __init__(self, renikud: Any = None, poly: Any = None,
                 native_override: Optional[dict] = None, trace: bool = False,
                 bot_rules: bool = True):
        # bot_rules: the additions marked "NOT the site's" (False = the site exactly).
        self.bot_rules = bot_rules
        self._renikud = renikud
        self._poly = poly
        self.native_override = native_override
        self.trace: Optional[List[dict]] = [] if trace else None

    @property
    def renikud(self):
        if callable(self._renikud) and not hasattr(self._renikud, "phonemize"):
            self._renikud = self._renikud()
        if self._renikud is None:
            raise RuntimeError("Hebrew text needs RenikudPlus (renikud.onnx)")
        return self._renikud

    @property
    def poly(self):
        if callable(self._poly) and not hasattr(self._poly, "phonemize"):
            self._poly = self._poly()
        if self._poly is None:
            raise RuntimeError("en/de/es/it/ru text needs polyg2p")
        return self._poly

    def _poly_phonemize(self, text: str, lang: str) -> str:
        code = os.environ.get("BLUE_ES_VARIANT", "es") if lang == "es" else lang
        if self.bot_rules and lang == "en":
            text = split_long_words(text)
        return self.poly.phonemize(text, code)

    def native(self, text: str, lang: str) -> str:
        """``g2p.native``: Hebrew through RenikudPlus as it is (speaker 0; points, when
        there are any, read as decode constraints by ``parse_points``), Russian
        through its G2P then stripSilentSeparatorTokens."""
        content = _LANG_LIST_BLOCK_RE.sub(" ", text)
        content = _LANG_LIST_TAG_RE.sub(" ", content)
        content = js_trim(_ANY_TAG_RE.sub(" ", content))
        if not content:
            return ""
        if self.native_override is not None and (lang, content) in self.native_override:
            out = self.native_override[(lang, content)]
        elif lang == "he":
            bare = _NIKUD_RE.sub("", content)
            if not _HEBREW_RE.search(bare):
                out = bare
            elif _NIKUD_RE.search(unicodedata.normalize("NFD", content)) and reads_points(self.renikud):
                # Pointed: the points are read (parse_points), not stripped.
                out = self.renikud.phonemize(content, niqqud="use")
            else:
                out = self.renikud.phonemize(bare)
        else:
            out = strip_silent_separator_tokens(self._poly_phonemize(content, "ru"))
        if self.trace is not None:
            self.trace.append({"lang": lang, "input": content, "output": out})
        return out

    def phonemize_segment(self, content: str, lang: str) -> str:
        """``phonemizeSegment`` with the release G2Ps."""
        content = strip_emoji(js_trim(strip_lang_tags(content)))
        if not content:
            return ""
        has_hebrew = _HEBREW_RE.search(content) is not None
        if has_hebrew or lang == "he":
            if not has_hebrew:
                return content
            return self.native(content, "he")
        if lang == "ru" or _CYRILLIC_RE.search(content):
            return self.native(content, "ru")
        if lang in POLY_LANGS:
            t = js_trim(_BRACKETED_RE.sub(" ", content))
            if not _ALNUM_RE.search(t):
                return t
            return self._poly_phonemize(t, lang)
        return content

    def phonemize_prepared(self, text: str, lang: str) -> str:
        """``Text.phonemize(text, lang, g2p)``: Latin runs of Hebrew tagged; inline
        ``<xx>...</xx>`` spans read by their own G2P; one tag-free IPA string."""
        lang = canonical_lang(lang)
        text = tag_latin_runs(text, lang)

        def clean(s: str) -> str:
            return js_trim(js_collapse_spaces(_LANG_TAG_RE.sub(" ", s)))

        spans = list(_INLINE_SPAN_RE.finditer(text))
        if not spans:
            return clean(self.phonemize_segment(text, lang))
        segs: List[Tuple[str, str]] = []
        last = 0
        for m in spans:
            segs.append((lang, text[last:m.start()]))
            segs.append((canonical_lang(m.group(1)), m.group(2)))
            last = m.end()
        segs.append((lang, text[last:]))
        live = [(lg, js_trim(t)) for lg, t in segs if js_trim(t)]
        parts: List[str] = []
        for k, (lg, src) in enumerate(live):
            if not _ALNUM_RE.search(src):
                parts.append(_DOUBLE_QUOTES_RE.sub("", src))
                continue
            ipa = normalize_ipa(strip_lang_tags(self.phonemize_segment(src, lg)), lg, final_period=False)
            if (k + 1 < len(live) and ipa.endswith(".") and not ipa.endswith("..")
                    and is_py_word_char(src[-1])):
                ipa = ipa[:-1].rstrip(_JS_SPACE_CHARS)
            parts.append(ipa)
        return clean(" ".join(p for p in parts if js_trim(p)))

    def phonemize_units(self, prepared: str, lang: str) -> List[str]:
        units = split_sentences(prepared) if lang == "ru" else [prepared]
        out = [self.phonemize_prepared(u, lang) for u in units]
        if self.bot_rules:
            # NOT the site's: a unit with no letter ("?!...") is not spoken (the model
            # was asked to say bare punctuation); a space before a final mark left by a
            # span join ("ˈɛs .") is removed.
            out = [_SPACE_BEFORE_MARK_RE.sub(r"\1", u) if _IPA_LETTER_RE.search(u) else "" for u in out]
        return out

    def plan(self, text: str, lang: str, max_ids: int = MAX_CHUNK_TOKENS) -> TextPlan:
        lang = model_lang(lang)
        if self.trace is not None:
            self.trace.clear()
        if self.bot_rules:
            prepared = bot_prepare(text, lang)
        else:
            prepared = prepare_text(text, lang)
        phonemes = self.phonemize_units(prepared, lang)
        if all(not p for p in phonemes) and any(c.isalpha() for c in prepared):
            raise ValueError(f"no phonemes were produced for this text, so it cannot be spoken: {prepared!r}")
        chunks = pack_chunks(phonemes, lang, max_ids)
        return TextPlan(prepared, phonemes, chunks, list(self.trace or []))


def ids_digest(ids: Sequence[int]) -> str:
    """Golden ``compact`` form of one chunk's ids: the first 16 hex digits of the
    SHA-256 of the ids written in decimal, joined by ",", UTF-8."""
    import hashlib
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode()).hexdigest()[:16]


def plan_digest(prepared: str, phonemes: Sequence[str], chunks: Sequence[str],
                token_ids: Sequence[Sequence[int]]) -> dict:
    """The golden ``compact`` expectation of a very long plan (tests/golden/README.md)."""
    import hashlib
    sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()  # noqa: E731
    return {
        "prepared_sha256": sha(prepared),
        "phonemes_sha256": sha("\n".join(phonemes)),
        "chunk_count": len(chunks),
        "total_ids": sum(len(i) for i in token_ids),
        "max_chunk_ids": max((len(i) for i in token_ids), default=0),
        "chunk_ids_sha256": [ids_digest(i) for i in token_ids],
        "first_chunk": chunks[0] if chunks else "",
        "last_chunk": chunks[-1] if chunks else "",
        "words_in_order": " ".join(chunks).split() == " ".join(phonemes).split(),
    }


# ── per-chunk inference (chunkFront / flow / chunkBack / limitPeak) ────────────

def limit_peak(audio: np.ndarray, limit: float = PEAK_LIMIT) -> np.ndarray:
    """blue_onnx ``limit_peak``: one gain (float64 limit/peak, then float32) when the
    peak is above the limit; quieter audio is untouched."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= limit or peak < 1e-9:
        return audio
    return (audio * np.float32(limit / peak)).astype(np.float32)


def silence_samples(sample_rate: int, seconds: float) -> int:
    return int(max(seconds, 0.0) * sample_rate)


def latent_geometry(duration: np.float32, sample_rate: int, frame_len: int) -> Tuple[int, int]:
    """(tLat, tMask): the width from trunc(seconds * sr) in float64, the mask from the
    float32 product, as the site rounds them."""
    t_lat = max(1, int((np.trunc(float(duration) * sample_rate) + frame_len - 1) // frame_len))
    prod32 = float(np.float32(duration) * np.float32(sample_rate))
    t_mask = int((np.trunc(prod32) + frame_len - 1) // frame_len)
    return t_lat, max(0, min(t_mask, t_lat))


@dataclass
class ChunkInfo:
    phonemes: str
    tokens: int
    raw_duration: float
    duration: float
    frames: int
    mask_frames: int
    samples: int
    peak: float
    speed_scale: float = 1.0   # the voice's factor for the chunk's language


class SiteEngine:
    """The four BlueV3 graphs, run per chunk exactly as the site runs them."""

    def __init__(self, dp, text_encoder, vector_estimator, vocoder, vocab: dict, cfg: dict):
        self.dp, self.text_encoder, self.ve, self.vocoder = dp, text_encoder, vector_estimator, vocoder
        self.char_to_id = {k: int(v) for k, v in vocab["char_to_id"].items()}
        self.pad_id = int(vocab.get("pad_id", 0))
        lt = vocab.get("lang_tag")
        if not isinstance(lt, dict):
            raise ValueError("vocab.json has no lang_tag: not a BlueV3 release bundle")
        self.tag = (lt.get("open", "<"), lt.get("close", ">"), lt.get("slash", "/"))
        ve_inputs = {i.name for i in vector_estimator.get_inputs()}
        if "cfg_scale" not in ve_inputs:
            raise ValueError("vector_estimator.onnx has no cfg_scale input: not a BlueV3 release graph")
        self.vocoder_input = vocoder.get_inputs()[0].name
        self.sample_rate = int(cfg["ae"]["sample_rate"])
        self.frame_len = int(cfg["ae"]["base_chunk_size"]) * int(cfg["ttl"]["chunk_compress_factor"])
        self.flow_dim = int(cfg["ttl"]["latent_dim"]) * int(cfg["ttl"]["chunk_compress_factor"])
        inf = (cfg.get("blue_release") or {}).get("inference") or {}
        self.join_silence = float(inf.get("join_silence_s", JOIN_SILENCE_S))
        self.max_chunk_tokens = int(inf.get("max_chunk_tokens", MAX_CHUNK_TOKENS))
        self.peak_limit = float(inf.get("peak_limit", PEAK_LIMIT))
        self.ve_runs = 0   # vector-estimator runs, for tests (one per step per chunk)

    def token_ids(self, phonemes: str, lang: str) -> List[int]:
        return encode_tagged(phonemes, lang, self.char_to_id, self.pad_id, self.tag)

    def synthesize_chunk(self, phonemes: str, lang: str, style_ttl: np.ndarray, style_dp: np.ndarray,
                         speed: float, steps: int, cfg_scale: float, seed: int = SEED,
                         speed_scale: Optional[dict] = None) -> Tuple[np.ndarray, ChunkInfo]:
        ids = self.token_ids(phonemes, lang)
        n = len(ids)
        text_ids = np.asarray([ids], dtype=np.int64)
        text_mask = np.ones((1, 1, n), dtype=np.float32)
        dur, *_ = self.dp.run(None, {"text_ids": text_ids, "style_dp": style_dp, "text_mask": text_mask})
        raw = np.float32(np.asarray(dur, dtype=np.float32).reshape(-1)[0])
        if not np.isfinite(raw):
            raise RuntimeError(f"the duration predictor returned {raw} s for this text")
        duration = chunk_duration(raw, speed, speed_scale, lang)
        text_emb, *_ = self.text_encoder.run(None, {"text_ids": text_ids, "style_ttl": style_ttl,
                                                    "text_mask": text_mask})
        t_lat, t_mask = latent_geometry(duration, self.sample_rate, self.frame_len)
        xt = np.random.default_rng(seed).standard_normal(self.flow_dim * t_lat).astype(np.float32)
        xt = xt.reshape(1, self.flow_dim, t_lat)
        if t_mask < t_lat:
            xt[:, :, t_mask:] = 0.0
        latent_mask = np.zeros((1, 1, t_lat), dtype=np.float32)
        latent_mask[..., :t_mask] = 1.0
        total = np.array([steps], dtype=np.float32)
        g = np.array([cfg_scale], dtype=np.float32)
        for step in range(steps):
            xt, *_ = self.ve.run(None, {
                "noisy_latent": xt, "text_emb": text_emb, "style_ttl": style_ttl,
                "latent_mask": latent_mask, "text_mask": text_mask,
                "current_step": np.array([step], dtype=np.float32), "total_step": total,
                "cfg_scale": g,
            })
            self.ve_runs += 1
        wav, *_ = self.vocoder.run(None, {self.vocoder_input: xt})
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        wav = limit_peak(wav, self.peak_limit)
        return wav, ChunkInfo(phonemes, n, float(raw), float(duration), t_lat, t_mask, int(wav.size), peak,
                         speed_scale_for(speed_scale, lang))

    def synthesize(self, chunks: Sequence[str], lang: str, style_ttl: np.ndarray, style_dp: np.ndarray,
                   speed: float, steps: int = DEFAULT_STEPS, cfg_scale: float = DEFAULT_CFG_SCALE,
                   seed: int = SEED, speed_scale: Optional[dict] = None
                   ) -> Tuple[np.ndarray, List[ChunkInfo]]:
        """Every chunk through the graphs in order, each after the join silence (none
        before the first). Refuses a recording that does not cover the text.
        ``speed_scale`` is the voice's (``Style.speed_scale``); None means 1.0."""
        gap = np.zeros(silence_samples(self.sample_rate, self.join_silence), dtype=np.float32)
        parts: List[np.ndarray] = []
        infos: List[ChunkInfo] = []
        requested = 0
        for i, chunk in enumerate(chunks):
            wav, info = self.synthesize_chunk(chunk, lang, style_ttl, style_dp, speed, steps, cfg_scale, seed,
                                              speed_scale=speed_scale)
            if i:
                parts.append(gap)
            parts.append(wav)
            infos.append(info)
            requested += max(1, int(np.ceil(info.duration * self.sample_rate)))
        if len(infos) != len(chunks):
            raise RuntimeError(f"synthesis lost text: {len(infos)} of {len(chunks)} chunks were spoken")
        produced = sum(i.samples for i in infos)
        if produced * 2 < requested:
            raise RuntimeError(
                f"synthesis produced {produced / self.sample_rate:.1f} s of audio for text that "
                f"needs about {requested / self.sample_rate:.1f} s")
        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return audio, infos


def front_for(tts) -> SiteFrontEnd:
    """The site's front end over an app.BlueTTS's RenikudPlus and polyg2p."""
    g2p = tts.g2p

    def poly():
        if g2p._poly is None:
            from polyg2p import Phonemizer
            g2p._poly = Phonemizer(data_dir=os.environ.get("POLYG2P_DATA"))
        return g2p._poly

    return SiteFrontEnd(renikud=g2p.renikud, poly=poly)


def engine_for(tts, vocab_path: str) -> SiteEngine:
    """The site's per-chunk inference over an app.BlueTTS's four ONNX sessions."""
    with open(vocab_path) as f:
        vocab = json.load(f)
    return SiteEngine(tts.dp_style_ort, tts.text_enc_ort, tts.vector_est_ort, tts.vocoder_ort,
                      vocab, tts.cfgs)


def from_app(app_module) -> Tuple[SiteFrontEnd, SiteEngine]:
    """The site flow over app.py's loaded graphs, RenikudPlus and polyg2p."""
    return front_for(app_module.TTS), engine_for(app_module.TTS, app_module.VOCAB_PATH)
