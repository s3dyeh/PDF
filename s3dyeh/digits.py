"""Offset-preserving decimal conversion for derived text and numeric comparisons."""

import re
from unicodedata import decimal

_NON_ASCII_DECIMAL = re.compile(r"(?![0-9])\d")
NUMERIC_SIGNS = str.maketrans("٬٫−٪", ",.-%")
_IN_NUMBER = re.compile(r"(?<=\d)[٬٫٪]|[−٫](?=\d)")
_PRINTED_NUMBER = re.compile(
    r"(?P<lead>[+\-−–—])?\s*(?P<whole>\d+(?:[,٬]\d{3})*)"
    r"(?:\s*[.٫رو]\s*(?P<fraction>\d+))?\s*(?P<trail>[\-−–—])?\s*(?P<percent>[%٪])?"
)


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
    """Normalize an isolated reading, including historical radix glyphs and trailing minus signs."""
    match = _PRINTED_NUMBER.fullmatch(text.strip())
    if match is None or (match["lead"] and match["trail"]):
        return text
    sign = "+" if match["lead"] == "+" else "-" if match["lead"] or match["trail"] else ""
    fraction = "." + normalize_digits(match["fraction"]) if match["fraction"] else ""
    percent = "%" if match["percent"] else ""
    return sign + numeric_literal(match["whole"]) + fraction + percent
