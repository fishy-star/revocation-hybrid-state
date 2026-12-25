"""Language identification. fastText lid.176 is not installed in this env, so this uses the
allowed fallback, langdetect, with its RNG seeded for determinism."""
from __future__ import annotations

from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0
BACKEND = "langdetect"


def detect_language(text: str) -> str:
    """ISO 639-1 code, or 'unk' when there is nothing to detect."""
    try:
        return detect(text) if text.strip() else "unk"
    except LangDetectException:
        return "unk"
