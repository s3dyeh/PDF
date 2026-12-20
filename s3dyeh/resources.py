"""Packaged translations and recognition vocabulary. No network or working-directory dependency."""

import json
import os
import re
from functools import cache
from html import escape
from importlib.resources import files
from string import Template
from types import MappingProxyType
from typing import Any, Mapping

from babel import Locale, numbers

from . import defaults

# Extraction tolerances and evidence requirements.
_ISO_ALPHA2_TERRITORY_CODE_LENGTH = 2


_ROOT = files(__package__).joinpath("resources")
_LANGUAGE = os.environ.get("S3DYEH_PDF_LANGUAGE", "").lower().strip()
_SUPPORTED = frozenset(("ar", "en"))
UI_LANGUAGE = _LANGUAGE if _LANGUAGE in _SUPPORTED else "ar"
MESSAGE_LANGUAGE = _LANGUAGE if _LANGUAGE in _SUPPORTED else "en"


@cache
def catalog(language: str) -> Mapping[str, str]:
    """Get the read-only catalog for a supported language. Fail on missing keys."""
    if language not in _SUPPORTED:
        raise ValueError(language)
    path = _ROOT.joinpath(f"{language}.json")
    return MappingProxyType(json.loads(path.read_text(encoding="utf-8")))


def message(code: str, /, **values: object) -> str:
    """Diagnostics and command help, in English by default."""
    return catalog(MESSAGE_LANGUAGE)[code].format(**values)


def ui(code: str, /, **values: object) -> str:
    """Reader and presentation labels, in Arabic by default."""
    text = catalog(UI_LANGUAGE)[code]
    return text.format(**values) if values else text


@cache
def rules(section: str) -> Mapping[str, Any]:
    """Read one package-owned vocabulary, independent of the interface language."""
    if section not in {"recognition", "prompts", "units", "glyphs"}:
        raise KeyError(section)
    values = json.loads(_ROOT.joinpath(f"{section}.json").read_text(encoding="utf-8"))
    if section == "recognition":
        for name, pattern in values.items():
            if name.endswith("_pattern"):
                values[name] = pattern.replace("{year}", values["year_pattern"])
    return MappingProxyType(values)


VOCABULARY = rules("recognition")
YEAR_PATTERN = VOCABULARY["year_pattern"]
# Read tender currencies for every territory in the installed CLDR data.
CURRENCIES = tuple(
    sorted(
        {
            code
            for territory in Locale.parse("en").territories
            if len(territory) == _ISO_ALPHA2_TERRITORY_CODE_LENGTH
            for code in numbers.get_territory_currencies(territory)
        }
    )
)
UNIT_RULES = MappingProxyType({**rules("units"), "currencies": CURRENCIES})
CURRENCY_CODES = "|".join(map(re.escape, CURRENCIES))


def viewer_html(separator: str) -> str:
    from .formats import READER_FORMATS

    template = Template(_ROOT.joinpath("viewer.html").read_text(encoding="utf-8"))
    labels = {k.removeprefix("ui."): escape(v) for k, v in catalog(UI_LANGUAGE).items() if k.startswith("ui.")}
    return template.substitute(
        labels,
        formats=json.dumps(READER_FORMATS),
        format_labels=json.dumps({k: ui("format." + k) for k in READER_FORMATS}).replace("<", r"\u003c"),
        separator=escape(separator),
        direction="rtl" if UI_LANGUAGE == "ar" else "ltr",
        language=UI_LANGUAGE,
        page_limit=defaults.VIEWER_PAGE_CHARACTERS,
        poll_ms=defaults.VIEWER_POLL_MS,
    )
