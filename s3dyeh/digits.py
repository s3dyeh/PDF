"""Offset-preserving decimal conversion for derived text and numeric comparisons."""

import re
from unicodedata import decimal

_NON_ASCII_DECIMAL = re.compile(r"(?![0-9])\d")
NUMERIC_SIGNS = str.maketrans("٬٫−٪", ",.-%")
_IN_NUMBER = re.compile(r"(?<=\d)[٬٫٪]|[−٫](?=\d)")


def normalize_digits(text: str) -> str:
    """Map Unicode decimal digits to ASCII without changing punctuation, order or length."""
    if text.isascii():
        return text
    return _NON_ASCII_DECIMAL.sub(lambda match: str(decimal(match[0])), text)


def number_text(text: str) -> str:
    """Use ASCII digits and separators in numbers. Keep prose and footnote markers intact."""
    if text.isascii():
        return text
    return _IN_NUMBER.sub(lambda match: match[0].translate(NUMERIC_SIGNS), normalize_digits(text))


def numeric_literal(text: str) -> str:
    """Fold signs even when typesetting separated them from the number."""
    return normalize_digits(text).translate(NUMERIC_SIGNS)


def printed_numeric_ink(text: str) -> str:
    """Keep the physical digit order, including the historical Arabic radix glyph."""
    if re.fullmatch(r"[+−–-]?\d+\s*ر\s*\d+[−–-]?", text):
        text = re.sub(r"\s*ر\s*", ".", text)
    if re.fullmatch(r"\d+(?:[.٫]\d+)?[−–-]", text):
        text = "-" + text[:-1]
    if re.fullmatch(r"[−–]\s*\d+(?:[.٫]\d+)?", text):
        text = "-" + text[1:].strip()
    return text
