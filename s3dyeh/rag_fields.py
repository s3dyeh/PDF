"""Formatting shared by source rows and analytical grids."""

import re
from html import escape
from typing import Any

Record = dict[str, Any]


def _plain(text: str) -> str:
    # Source strings are data. Keep markup, image links and headings out of the index.
    text = escape(" ".join(text.split()).replace("ـ", ""), quote=False).replace("&amp;", "&")
    if text.startswith("#"):
        text = "\\" + text
    return re.sub(r"([\\\[\]*\x60_])", r"\\\1", text)


def _join(items: list[str], separator: str = " · ") -> str:
    return separator.join(dict.fromkeys(s for s in items if s))


def _value(f: Record) -> str:
    value = _plain(f["value"])
    if status := f.get("data_status"):
        value += f" ({_plain(status)})"
    return value


def _units(f: Record) -> str:
    return _join([_plain(f.get(k, "")) for k in ("unit_ar", "unit_en")], " / ") or _plain(f.get("unit", ""))
