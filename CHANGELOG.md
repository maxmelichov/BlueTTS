# Changelog

## Unreleased

### Fixed
- Release bundles (BlueV3): text in he/en/es/de/it/ru is now read exactly as the BlueV3 reference
  (`site_flow.py`, bluetts.com, MamboTTS) reads it. The reference is vendored as `blue_onnx/siteflow.py`
  and its 693 golden cases are checked by `tests/test_golden_siteflow.py` (all pass).
  - Pointed Hebrew is read from its points (RenikudPlus `niqqud="use"` plus the reference's extra marks):
    `אָלֶף` ʔˈalef, `בֵּית` bˈet, `דָּלֶת` dˈalet, `הֵא` hˈe, `פֵּא` pˈe, `פֵא` fˈe, `שִׂין` sˈin
    (were ʔˈelef, bˈajit, dˈelet, hˈa, pˈa, pˈa, ʃˈin).
  - Text rules and number reading follow the reference (heb-tts-normalizer for Hebrew): decimals are
    feminine (`2.8` ... ʃmonˈe), Latin all-caps acronyms are spelled (`ABS` ˌeɪbˌiːˈɛs), a lone capital
    `A` / `I` in Hebrew text is read as the letter (`אפשרות A` ... ˈeɪ, was the article ɐ), plus phones,
    e-mails, URLs, dates, units, fractions, emoji and invisible characters as in the golden cases.
  - Chunks are the reference's sentence chunks (`ChunkPacker`).
- v2 bundles (no `blue_release`) and Yiddish are unchanged.

### Added
- `seed: int | None = None` on `BlueTTS.synthesize`, `BlueTTS.stream`, `TextToSpeech.__call__` and
  `TextToSpeech.batch`. An int draws each chunk's initial noise from a local `np.random.default_rng(seed)`,
  so the same seed and input give bit-identical audio; `None` keeps the previous random behaviour.
- `TextProcessor.plan(text, lang)` (release bundles): prepared text, phonemes and chunks, without synthesis.
- `tests/golden/sync.sh`: re-vendors `siteflow.py` and the golden cases from a BlueV3 checkout.

### Dependencies
- `renikud-plus==0.6.0` (was unpinned; 0.6.0 reads pointed input), `regex`, `heb-tts-normalizer==0.2.0`.
