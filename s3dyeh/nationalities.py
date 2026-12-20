"""Resolve demographic headers only, independently of the document's origin."""

from __future__ import annotations

import re
from functools import cache, lru_cache
from typing import NamedTuple

from babel import Locale
from babel.numbers import get_currency_name, get_territory_currencies
from countryinfo import CountryInfo

from . import defaults
from .book import normalize_for_search
from .currencies import MENTION
from .resources import VOCABULARY

# Extraction tolerances and evidence requirements.
_ARABIC_DEMONYM_PAIR_LENGTH = 2
_COMPLEMENTARY_GROUP_COUNT = 2



class Population(NamedTuple):
    label: str
    excluded: str = ""


@cache
def _demonyms() -> dict[str, str]:
    """Match complete labels. Ignore spellings which would identify multiple groups."""
    candidates: dict[str, set[str]] = {}
    territories = Locale.parse("ar").territories
    for country in CountryInfo().all().values():
        territory = country.get("ISO", {}).get("alpha2")
        name = country.get("demonym")
        if not territory or not name:
            continue
        aliases = {name}
        for code in get_territory_currencies(territory):
            # A shared currency cannot establish a single nationality. Require agreement
            # between the English descriptor and the territory's recorded demonym.
            descriptor = get_currency_name(code, locale="en").rsplit(" ", 1)[0]
            if not (name == descriptor or name.startswith(descriptor + " ")):
                continue
            aliases.add(descriptor)
            arabic = get_currency_name(code, locale="ar").split()
            if len(arabic) == _ARABIC_DEMONYM_PAIR_LENGTH and arabic[-1].endswith("ي"):
                aliases.add(arabic[-1])
        local = territories.get(territory, "").removeprefix("ال")
        if local and " " not in local:
            aliases.add(local.removesuffix("ة").removesuffix("يا") + "ي")
        for alias in aliases:
            key = normalize_for_search(alias)
            if key.endswith("ي"):
                forms = {key + suffix for suffix in ("", "ة", "ون", "ين", "ات")}
            else:
                forms = {key, key + "s"}
            for form in forms:
                candidates.setdefault(form, set()).add(name)
    # A destination can be spelled like a feminine demonym. A bare country
    # label is insufficient evidence for assigning a population class.
    places = {
        normalize_for_search(value).removeprefix("ال")
        for language in ("ar", "en")
        for value in Locale.parse(language).territories.values()
    }
    # A long-form Arabic place name can appear with only its definite final adjective.
    places.update(
        normalize_for_search(place.split()[-1]).removeprefix("ال")
        for place in territories.values()
        if " " in place and place.split()[-1].startswith("ال") and place.endswith("ة")
    )
    return {k: next(iter(v)) for k, v in candidates.items() if len(v) == 1 and k not in places}


@lru_cache(maxsize=defaults.UNIT_CACHE_SIZE)
def population(label: str) -> Population | None:
    """A negative header retains the excluded class for complementary total checks."""
    if MENTION.search(label):
        return None
    found = set()
    # Join line wraps within one script before matching a full header.
    for part in re.split(r"[/|]|(?<=[ء-ي])\s+(?=[a-z])|(?<=[a-z])\s+(?=[ء-ي])", normalize_for_search(label)):
        key = part.strip(" ()")
        base = re.sub(VOCABULARY["negative_prefix_pattern"], "", key)
        word = base.removeprefix("ال")
        if word in VOCABULARY["foreign_labels"] and key == base:
            found.add(Population(VOCABULARY["expatriate_label"]))
            continue
        name = VOCABULARY["national_label"] if word in VOCABULARY["national_labels"] else _demonyms().get(word)
        if name:
            found.add(Population(name) if key == base else Population(VOCABULARY["expatriate_label"], name))
    return next(iter(found)) if len(found) == 1 else None


def complementary_groups(labels: list[Population]) -> bool:
    if len(labels) != _COMPLEMENTARY_GROUP_COUNT:
        return False
    foreign = [group for group in labels if group.label == VOCABULARY["expatriate_label"]]
    return len(foreign) == 1 and (not foreign[0].excluded or foreign[0].excluded in {g.label for g in labels})
