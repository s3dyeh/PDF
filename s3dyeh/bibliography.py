"""Recover bibliographic fields and contents from the document's own pages."""

from __future__ import annotations

import re
from calendar import month_name
from datetime import date
from html import unescape
from statistics import median
from typing import TYPE_CHECKING, Any
from unicodedata import normalize

import pymupdf
from babel.dates import get_month_names
from babel.localedata import locale_identifiers

from .digits import normalize_digits
from .ligatures import _restore_lines
from .outline import PdfDocumentOutline, _Line, _lines
from .rtl import visual_line

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .bibliography_ocr import PublicationRegion

_YEAR = r"[1-9]\d{3}"
_YEAR_RANGE = re.compile(rf"({_YEAR})\s*(?:[-–—]|to|through|الى)\s*({_YEAR})")
_ISSUE = re.compile(r"(?:\b(?:issue|edition)\s*(?:no\.?\s*)?|(?:العدد|الاصدار|الطبعة)\s*)[:#-]?\s*(\d{1,4})(?!\d)", re.I)
_RELEASE = re.compile(r"\b(?:release(?:d)?(?:\s+(?:date|year|on))?|publication\s+(?:date|year)|published(?:\s+on)?"
                      r"|(?:ال)?اصدار|تاريخ النشر|سنة النشر)\b", re.I)
_DATA = re.compile(r"\b(?:data(?:\s+(?:period|year))?|reporting period|reference period|coverage period|بيانات|فترة البيانات)\b", re.I)
_DATE_FIELDS = {"publication_date": _RELEASE, "reporting_period": _DATA}
_PUBLICATION_PRIORITY = {"cover_edition": 0, "cover_edition_date": 0, "title_page": 0, "recommended_citation": 1}
_PERIOD_STATEMENT = re.compile(r"\b(?:covers?(?: mainly)? (?:the )?(?:period(?: of)? )?"
                              r"|(?:data|survey) for the period(?: of)? "
                              r"|(?:و)?ي\s*غ\s*ط\s*ي(?: بشكل اساس\s*ي)? الفترة(?: من)?\b|(?:للفترة|خلال الفترة) من\b)", re.I)
_NEXT_CLAUSE = re.compile(r"\s+(?:which|and|الذي|والتي)\b|[.;،]")
_FRONT_MATTER = re.compile(r"\b(?:foreword|preface|copyright|imprint|isbn|issn|حقوق النشر|جميع الحقوق|تقديم|تمهيد)\b", re.I)
_COPYRIGHT = re.compile(r"©|\bcopyright\b|\b(?:all rights reserved|(?:جميع )?(?:ال)?حقوق (?:النشر|الطبع|محفوظ[ةه]))\b", re.I)
_CITATION = re.compile(r"\b(?:suggested citation|recommended citation|please cite|حالة (?:الا?قتباس|الاستشهاد)|"
                       r"يرجى الاشارة الى المطبوع[ةه])\b", re.I)
_EDITION_LABEL = r"(?:issue|edition|vol(?:ume)?\.?|العدد|(?:ال)?طبع[ةه]|(?:ال)?اصدار|المجلد)"
_EDITION_WORD = re.compile(rf"\b{_EDITION_LABEL}(?!\w)", re.I)
_FINDINGS_LABEL = re.compile(r"(?:(?:key|main|survey)\s+)?(?:findings|results)|(?:اهم\s+)?(?:ال)?نتا\s*ئج", re.I)
_YEAR_TOKEN = re.compile(rf"(?<!\d){_YEAR}(?!\d)")
_HIJRI_PREFIX = re.compile(r"(?:\bhijri|\bah|ه(?:جري[ةه]?)?)\W*$", re.I)
_HIJRI_SUFFIX = re.compile(r"\s*(?<![^\W\d_])(?:hijri\b|ah\b|ه(?:جري[ةه]?)?(?!\w))", re.I)
_CITATION_YEAR = re.compile(rf"(?<!\d)(?:[،,(]\s*({_YEAR})(?!\d)|م\s*({_YEAR})(?!\d)|({_YEAR})\s*م\b)")
_PUBLICATION_FRONT_PAGES = 6
_COVER_MIDDLE = (0, .27, 1, .54)
_COVER_FOOTER = (0, .78, 1, 1)
_CONTENTS = re.compile(r"(?:table of )?contents|index|(?:قائمة )?(?:المحتويات|املحتويات)(?:\s*/?\s*تابع)?|الفهرس", re.I)
_GENERIC_BOOKMARKS = {"blank page", "untitled", "cover", "new bookmark", "صفحة فارغة"}
_TITLE_WORDS = re.compile(r"\b(?:report|year\s?book|bulletin|survey|statistics|تقرير|التقرير|(?:الا+|اال)?حصاءات|احصاءات|الاحصائي|نشرة|مؤشرات|المؤشرات)\b", re.I)
_QUOTED_TITLE = re.compile(r'''(?:كتيب|كتاب|تقرير|نشرة|bulletin|report|booklet)\s+["“«]([^"”»\n]{5,120})["”»]''', re.I)
_PUBLISHER = re.compile(r"\b(?:publisher\s*:|(?:published|issued)(?:\s+annually)?\s+by|الناشر\s*:|(?:ال)?صادرة عن|يصدرها?)\s+", re.I)
_AGENCIES = (
    (re.compile(r"National Cent(?:re|er) for Statistics and Information", re.I), "National Centre for Statistics and Information"),
    (re.compile(r"(?:المركز|املركز) (?:الوطني|الوطين) (?:للاحصاء|لالحصاء|اللحصاء)(?:\d{4}[^.]{0,80})? (?:والمعلومات|واملعلومات)"),
     "المركز الوطني للإحصاء والمعلومات"),
    (re.compile(r"جهاز التخطيط و(?:الاحصاء|االحصاء)"), "جهاز التخطيط والإحصاء"),
    (re.compile(r"الهيئة (?:الاتحادية|االتحادية) للتنافسية و(?:الاحصاء|االحصاء)"), "الهيئة الاتحادية للتنافسية والإحصاء"),
)
_LEADER_PAGE = re.compile(r"(?<!\d)(\d{1,3})\s*[.·…]{3,}|[.·…]{3,}\s*(\d{1,3})(?!\d)")
_INDEX_TABLES = re.compile(r"\b(?:bulletin tables|tables no\.?|جداول النشرة|رقم الجدول)\b", re.I)
_PAGE_RANGE = re.compile(r"(\d{1,3})(?:\s*[-–]\s*(\d{1,3}))?")
_HEADING_NUMBER = re.compile(r"^(?:chapter|section|subsection|الفصل|القسم(?: الفرعي)?)\s+([\w]+)\s*[:.\-–]", re.I)
_CHAPTER = re.compile(r"^(?:chapter|الفصل)\s+\w+\s*[:.\-–]", re.I)
_TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
_ARABIC = re.compile(r"[\u0621-\u064a]")


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[\u0640\u200b-\u200f\u202a-\u202e\u2066-\u2069]", "", normalize("NFKC", text)).split())


def _key(text: str) -> str:
    text = re.sub(r"[\u064b-\u065f\u0670]", "", _clean(normalize_digits(text)))
    return text.translate(str.maketrans("أإآٱ", "اااا")).casefold()


def _imprint_key(text: str) -> str:
    """Remove encoding noise within Arabic words in older PDF text layers."""
    key = re.sub(r"[\x00-\x1f\x7f-\x9f\ufffd]", "", _key(text))
    key = re.sub(r"(?<=[\u0621-\u064a])[a-zà-ÿ](?=[\u0621-\u064a])", "", key)
    return re.sub(r"\bاال", "الا", key)


_MONTHS = {
    _key(name).rstrip("."): number
    for language in locale_identifiers()
    if language.split("_", 1)[0] in {"en", "ar"}
    for width in ("wide", "abbreviated")
    for number, name in get_month_names(width, locale=language).items()
}
_MONTH = "|".join(re.escape(name) for name in sorted(_MONTHS, key=len, reverse=True))
_MONTH_WORD = re.compile(rf"(?<![^\W\d_])(?:{_MONTH})(?![^\W\d_])")
_MONTH_YEAR = re.compile(rf"(?:(?P<day>\d{{1,2}})\s+)?(?P<month>{_MONTH})[.\s,/-]+(?P<year>{_YEAR})")
_YEAR_MONTH = re.compile(rf"(?P<year>{_YEAR})[.\s,/-]+(?P<month>{_MONTH})[.]?")
_QUARTER = re.compile(rf"(?=.*\b({_YEAR})\b)(?:\(?{_YEAR}\)?\s*)?(?:q([1-4])|الربع\s+(الاول|الثاني|الثالث|الرابع))"
                      rf"(?:\s+(?:(?:من\s+)?(?:العام|عام|سنة)|of(?: the year)?))?(?:\s*\(?{_YEAR}\)?)?")


def _period(text: str) -> tuple[str, str] | None:
    value = re.sub(r"(?<!\w)م\s*(?=\d)|(?<=\d)\s*م(?!\w)", "", _imprint_key(text)).strip(" .:–—-")
    if value.startswith("(") and value.endswith(")"):
        value = value[1:-1].strip()
    value = re.sub(r"\s*[-–—]+\s*", "-", value)
    if match := _YEAR_RANGE.fullmatch(value):
        start, end = match.groups()
        return (f"{start}/{end}", f"{start}–{end}") if start <= end else None
    if re.fullmatch(_YEAR, value):
        return value, value
    if match := _QUARTER.fullmatch(value):
        year, digit, word = match.groups()
        quarter = digit or str(("الاول", "الثاني", "الثالث", "الرابع").index(word) + 1)
        return f"{year}-Q{quarter}", f"Q{quarter} {year}"
    if match := re.fullmatch(rf"{_YEAR}-\d{{2}}-\d{{2}}", value):
        try:
            day = date.fromisoformat(match[0])
        except ValueError:
            return None
        return day.isoformat(), f"{day.day} {month_name[day.month]} {day.year}"
    if match := _MONTH_YEAR.fullmatch(value) or _YEAR_MONTH.fullmatch(value):
        year, month = int(match["year"]), _MONTHS[match["month"]]
        if day := match.groupdict().get("day"):
            try:
                day_number = date(year, month, int(day))
            except ValueError:
                return None
            return day_number.isoformat(), f"{day_number.day} {month_name[month]} {year}"
        return f"{year}-{month:02}", f"{month_name[month]} {year}"
    return None


def _field(value: str, source_page: int, evidence: str, *, display: str = "") -> dict[str, Any]:
    return {"value": value, "source_page": source_page, "evidence": _clean(evidence), **({"display": display} if display else {})}


def _gregorian_years(key: str) -> set[str]:
    """Read printed years while leaving explicitly labelled Hijri years in their own calendar."""
    tokens = list(re.finditer(rf"(?<!\d)0*({_YEAR})(?!\d)", key))
    years = set()
    for i, token in enumerate(tokens):
        suffix = key[token.end():tokens[i + 1].start() if i + 1 < len(tokens) else len(key)]
        if _HIJRI_SUFFIX.match(suffix) or i == 0 and _HIJRI_PREFIX.search(key[:token.start()]):
            continue
        years.add(token[1])
    return years


def _context_date(text: str) -> tuple[str, str] | None:
    """Read one Gregorian date from a short, already classified bibliographic passage."""
    if period := _period(text):
        return period
    key = _imprint_key(text)
    years = _gregorian_years(key)
    months = {_MONTHS[m[0]] for m in _MONTH_WORD.finditer(key)}
    if len(years) != 1 or len(months) > 1:
        return None
    year = next(iter(years))
    if months:
        month = next(iter(months))
        return f"{year}-{month:02}", f"{month_name[month]} {year}"
    return year, year


def _title_date(text: str) -> tuple[str, str] | None:
    """Match a standalone dateline, including equivalent month names separated by a slash."""
    key = _imprint_key(text).strip(" ،,.:–—-")
    key = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", key)
    dates = {_period(part.strip(" ،,.:–—-")) for part in (key, *key.split("/"))}
    months = {value for value in dates if value and re.fullmatch(rf"{_YEAR}-\d{{2}}", value[0])}
    if not months:
        literal = _context_date(key)
        remainder = _YEAR_TOKEN.sub("", _MONTH_WORD.sub("", key)).strip(" ،,.:–—-/")
        if literal and len(literal[0]) == 7 and remainder in {"", "م"}:
            months.add(literal)
    return next(iter(months)) if len(months) == 1 else None


def _edition_date(lines: list[str], page: int) -> dict[str, Any]:
    """Recover a date printed alongside an edition label on the same cover."""
    candidates: dict[str, dict[str, Any]] = {}

    def accept(period: tuple[str, str] | None, evidence: str) -> None:
        if period is None or "/" in period[0] or "-Q" in period[0]:
            return
        value, display = period
        year_only = len(value) == 4
        candidates.setdefault(value, {
            **_field(value, page, evidence, display=f"{value} (edition year)" if year_only else display),
            "basis": "cover_edition" if year_only else "cover_edition_date",
        })

    for index, line in enumerate(lines):
        key = _imprint_key(line)
        marker = _EDITION_WORD.search(key)
        if not marker or _DATA.search(key) or _COPYRIGHT.search(key) or re.search(r"\b(?:الربع|quarter|q[1-4])\b", key):
            continue
        if period := _context_date(key):
            accept(period, line)
            continue
        for offset in (-1, 1):
            for distance in range(1, 4):
                neighbor = index + offset * distance
                if not 0 <= neighbor < len(lines):
                    break
                literal = lines[neighbor]
                if len(literal) > 100 or _DATA.search(_key(literal)):
                    break
                if period := _period(literal):
                    accept(period, f"{literal} | {line}")
                    month_line = neighbor + offset
                    if len(period[0]) == 4 and 0 <= month_line < len(lines):
                        if month_date := _title_date(f"{lines[month_line]} {literal}"):
                            accept(month_date, f"{lines[month_line]} {literal} | {line}")
                    break
                if offset == 1 and distance == 1:
                    # An edition or imprint can pair a Gregorian and Hijri year on one line.
                    if _HIJRI_SUFFIX.search(_imprint_key(literal)) and (period := _context_date(literal)):
                        accept(period, f"{literal} | {line}")
                        break

    years = {value[:4] for value in candidates}
    if len(years) != 1:
        return {}
    precise = max(candidates, key=len)
    if all(value == precise or precise.startswith(value + "-") for value in candidates):
        return candidates[precise]
    return candidates.get(next(iter(years)), {})


def _publication_refines(existing: dict[str, Any], candidate: dict[str, Any]) -> bool:
    """A new date can fill missing precision without changing a printed year or month."""
    return candidate["value"].startswith(existing["value"] + "-")


def _imprint_evidence(lines: list[str], page: int) -> dict[str, dict[str, Any]]:
    rights, citations, cited_titles = {}, {}, {}
    for index, line in enumerate(lines):
        key = _imprint_key(line)
        rights_context = " ".join(lines[index:index + 3]).strip(" .،")
        window = re.sub(r"[^\w©]+", " ", _imprint_key(rights_context)).strip()
        copyright = _COPYRIGHT.search(key)
        if copyright or _COPYRIGHT.match(window):
            if copyright and (period := _context_date(line)):
                rights.setdefault(period[0], _field(period[0], page, line, display=period[1]))
            else:
                for distance in range(1, 5):
                    nearby = lines[max(0, index - distance):index]
                    nearby = [part for part in nearby if part.strip(" .،–—-")]
                    if not nearby:
                        continue
                    if any(_RELEASE.search(_key(part)) or _EDITION_WORD.search(_key(part)) for part in nearby):
                        break
                    literal = " ".join(nearby)
                    if named := _title_date(literal):
                        rights.setdefault(named[0], _field(named[0], page, f"{literal} | {rights_context}", display=named[1]))
                        break
        if marker := _CITATION.search(key):
            # The attribution year has citation punctuation or a Gregorian-year label.
            # A second year in the cited title usually describes the data or edition.
            nearby = [key[marker.end():], *(_imprint_key(part) for part in lines[index + 1:index + 3])]
            years = {next(part for part in match.groups() if part) for match in _CITATION_YEAR.finditer(" ".join(nearby))}
            if len(years) == 1:
                year = next(iter(years))
                evidence = " ".join(lines[index:index + 3])[:420]
                citations.setdefault(year, {**_field(year, page, evidence, display=f"{year} (recommended citation year)"),
                                            "basis": "recommended_citation"})
                # A year inside the cited title has a different role from the
                # bibliographic year. Require the title year to recur outside the citation.
                title_years = set(_YEAR_TOKEN.findall(" ".join(nearby))) - {year}
                if len(title_years) == 1:
                    cited_titles[year] = next(iter(title_years))
    fields = {}
    if len(rights) == 1:
        fields["copyright_date"] = next(iter(rights.values()))
    if len(citations) == 1:
        fields["publication_date"] = next(iter(citations.values()))
        if year := cited_titles.get(fields["publication_date"]["value"]):
            fields["cited_title_year"] = _field(year, page, fields["publication_date"]["evidence"])
    return fields


def _front_page_evidence(lines: list[str], page: int, *, cover: bool) -> dict[str, dict[str, Any]]:
    fields: dict[str, dict[str, Any]] = {}
    references, findings, imprinted_months = {}, {}, {}
    # Large bodies of prose are weak evidence for edition and standalone datelines.
    sparse = sum(map(len, lines)) <= 600
    if (cover or sparse) and (edition := _edition_date(lines, page)):
        fields["publication_date"] = edition
    for i, line in enumerate(lines):
        key = _imprint_key(line)
        if cover:
            for count in (1, 2, 3):
                evidence = " ".join(lines[i:i + count])
                match = _YEAR_TOKEN.search(_key(evidence))
                if match and _FINDINGS_LABEL.fullmatch(_key(evidence)[:match.start()].strip(" :-–")):
                    year = match[0]
                    findings[year] = _field(year, page, evidence, display=f"{year} (findings year)")
                    break
        if _TITLE_WORDS.search(key) and not _COPYRIGHT.search(key) and not _CITATION.search(key):
            for candidate in (line, " ".join(lines[i:i + 2])):
                years = set(_YEAR_TOKEN.findall(_imprint_key(candidate)))
                if len(years) == 1:
                    year = next(iter(years))
                    references[year] = _field(year, page, candidate, display=f"{year} (reference year)")
                    break
        if not (_COPYRIGHT.search(key) or _DATA.search(key) or _RELEASE.search(key)):
            for parts in (lines[i:i + 1], lines[i:i + 2]):
                literal = " ".join(parts)
                if period := _title_date(literal):
                    imprinted_months.setdefault(period[0], _field(period[0], page, literal, display=period[1]))
            if sparse and _HIJRI_SUFFIX.search(key) and (period := _context_date(line)):
                imprinted_months.setdefault(period[0], _field(period[0], page, line, display=period[1]))
    if sparse and "publication_date" not in fields and len(imprinted_months) == 1:
        fields["publication_date"] = {**next(iter(imprinted_months.values())), "basis": "title_page"}
    for field, values in (("reporting_period", findings),
                          ("reference_year_candidate", references), ("title_page_date", imprinted_months)):
        if len(values) == 1:
            fields[field] = next(iter(values.values()))
    return fields


def _resolve_imprint(fields: dict[str, Any]) -> None:
    published = fields.get("publication_date", {})
    rights = fields.get("copyright_date", {})
    title_date = fields.get("title_page_date", {})
    if (published.get("basis") == "recommended_citation" and title_date and rights
            and title_date["value"] == rights["value"] and title_date["value"].startswith(published["value"] + "-")):
        fields["publication_date"] = {**title_date, "basis": "title_page_and_imprint",
                                      "corroborating_source_page": rights["source_page"],
                                      "corroborating_evidence": rights["evidence"]}
    reference = fields.get("reference_year_candidate", {})
    cited = fields.get("cited_title_year", {})
    if (reference and reference["value"] == cited.get("value") and published
            and int(reference["value"]) < int(published["value"][:4])):
        fields.setdefault("reporting_period", {**reference, "basis": "cited_title_year",
                                               "corroborating_source_page": cited["source_page"],
                                               "corroborating_evidence": cited["evidence"]})


def _date_evidence(text: str, page: int, *, cover: bool = False, front: bool = False) -> dict[str, dict[str, Any]]:
    """Separate publication, reporting and rights dates using their printed context."""
    # Strip OCR Markdown emphasis without treating text in the page as instructions.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"</(?:td|th|tr|li|p)\s*>", "\n", text, flags=re.I)
    text = unescape(re.sub(r"</?[a-z][^>]*>", "", text, flags=re.I))
    lines = [_clean(re.sub(r"[*_`]", " ", line)).strip("# ") for line in re.split(r"[\n|;]", text) if line.strip()]
    candidates: dict[str, dict[str, dict[str, Any]]] = {field: {} for field in _DATE_FIELDS}

    def accept(field: str, literal: str, evidence: str, *, contextual: bool = False) -> None:
        if period := (_context_date(literal) if contextual else _period(literal)):
            value, display = period
            if field != "publication_date" or not ("/" in value or "-Q" in value):
                candidates[field].setdefault(value, _field(value, page, evidence, display=display))

    def accept_after(field: str, index: int) -> None:
        following = lines[index + 1:index + 4]
        if len(following) == 3 and re.fullmatch(r"[-–—]|to|through|الى", _key(following[1])):
            literal = " ".join(following)
            if _YEAR_RANGE.fullmatch(_key(literal)):
                accept(field, literal, " ".join([lines[index], *following]))
                return
        if len(following) >= 2 and _key(following[0]).rstrip(".") in _MONTHS and re.fullmatch(_YEAR, _key(following[1])):
            accept(field, " ".join(following[:2]), " ".join([lines[index], *following[:2]]))
            return
        if following:
            accept(field, following[0], f"{lines[index]} {following[0]}")

    for i, line in enumerate(lines):
        key = _imprint_key(line)
        if not key or len(key) > 240:
            continue
        for field, marker in _DATE_FIELDS.items():
            if not marker.search(key):
                continue
            remainder = marker.sub(" ", key).replace(":", " ").strip(" –—-")
            if remainder:
                if (remainder.rstrip(".") in _MONTHS and i + 1 < len(lines) and re.fullmatch(_YEAR, _key(lines[i + 1]))):
                    accept(field, f"{remainder} {lines[i + 1]}", f"{line} {lines[i + 1]}")
                else:
                    accept(field, remainder, line, contextual=front and field == "publication_date"
                           and not re.search(r"\b(?:الربع|quarter|q[1-4])\b", remainder))
            else:
                accept_after(field, i)
        if match := _PERIOD_STATEMENT.search(key):
            literal = _NEXT_CLAUSE.split(key[match.end():], maxsplit=1)[0].strip(" :")
            if literal:
                accept("reporting_period", literal, line)
            else:
                accept_after("reporting_period", i)

    if cover and not candidates["reporting_period"]:
        release_dates = candidates["publication_date"]
        release = next(iter(release_dates)) if len(release_dates) == 1 else ""
        for line in lines:
            if period := _period(line):
                value, _display = period
                if "-Q" in value:
                    accept("reporting_period", line, line)
                elif len(value) == len(release) == 7 and value < release and _TITLE_WORDS.search(_key(text)):
                    # Preserve the release label that distinguishes the two printed months.
                    accept("reporting_period", line, f"{line} | {release_dates[release]['evidence']}")

    fields = {field: next(iter(values.values())) for field, values in candidates.items() if len(values) == 1}
    published = candidates["publication_date"]
    if len(published) > 1:
        precise = max(published, key=len)
        if all(precise == value or precise.startswith(value + "-") for value in published):
            fields["publication_date"] = published[precise]
    if front or cover:
        for field, evidence in (_front_page_evidence(lines, page, cover=cover) | _imprint_evidence(lines, page)).items():
            if field not in candidates or not candidates[field]:
                fields[field] = evidence
            elif (field == "publication_date" and field in fields and evidence.get("basis") == "cover_edition_date"
                  and _publication_refines(fields[field], evidence)):
                fields[field] = evidence
    return fields


def _recover_dates(
    document: pymupdf.Document, fields: dict[str, Any], selected_pages: set[int],
    read: Callable[[pymupdf.Page, int, PublicationRegion | None], str], prior_ocr: dict[int, str],
) -> None:
    from .bibliography_ocr import imprint_regions

    candidates = dict.fromkeys((*range(1, min(_PUBLICATION_FRONT_PAGES, len(document)) + 1), len(document)))
    for number in candidates:
        if number not in selected_pages:
            continue
        cover = number in {1, len(document)}
        missing = _DATE_FIELDS.keys() - fields.keys()
        published = fields.get("publication_date")
        refine_cover = (cover and published is not None and len(published["value"]) == 4
                        and number in {1, published["source_page"]})
        if not missing and not refine_cover:
            continue
        needed = set(missing)
        if refine_cover:
            needed.add("publication_date")
        if "publication_date" in missing:
            needed.update({"copyright_date", "title_page_date"} - fields.keys())
        if "reporting_period" in missing:
            needed.update({"reference_year_candidate", "cited_title_year"} - fields.keys())
        page = document[number - 1]
        native = _visible_date_text(page)
        front_matter = bool(_FRONT_MATTER.search(_key(native)))
        paint = page.get_bboxlog()
        artwork = any(kind == "fill-image" for kind, *_ in paint)
        outlines = sum(kind in {"fill-path", "stroke-path"} for kind, *_ in paint)
        previous = _date_evidence(prior_ocr.get(number, ""), number, cover=cover, front=True)
        if not (needed & previous.keys() or front_matter or cover and (artwork or outlines >= 8)
                or number not in prior_ocr and (artwork or outlines >= 8)):
            continue
        # Read small publication imprints at the bottom independently of the artwork.
        regions = (_COVER_FOOTER, _COVER_MIDDLE, None) if cover and (artwork or outlines >= 8) else (None,)
        if "publication_date" not in needed and len(regions) > 1:
            regions = (_COVER_MIDDLE, _COVER_FOOTER, None)
        if not cover and artwork and not any(c.isalpha() for c in native):
            regions = (*imprint_regions(page), _COVER_MIDDLE, None)
        for region in regions:
            first = _date_evidence(read(page, 0, region), number, cover=cover, front=True)
            found = needed & first.keys()
            if "publication_date" in found and published and not _publication_refines(published, first["publication_date"]):
                found.remove("publication_date")
            if not found:
                continue
            second = _date_evidence(read(page, 1, region), number, cover=cover, front=True)
            verified = False
            for field in sorted(found & second.keys()):
                if first[field]["value"] == second[field]["value"]:
                    evidence = {**first[field], "source": "ocr", "verification": "ocr_agreement",
                                "confirmation_evidence": second[field]["evidence"]}
                    if region == _COVER_FOOTER:
                        evidence["source_region"] = "cover_footer"
                    fields[field] = evidence
                    needed.remove(field)
                    verified = True
            if verified:
                _resolve_imprint(fields)
                remaining = needed & (_DATE_FIELDS.keys() - fields.keys())
                if not remaining and not (refine_cover and "publication_date" in needed):
                    break


def _page_spans(page: pymupdf.Page, *, logical: bool = False) -> list[tuple[str, float, float]]:
    rect = page.rect
    rows = {}
    text_page = page.get_textpage(flags=_TEXT_FLAGS)
    data = text_page.extractRAWDICT() if logical else text_page.extractDICT()
    repaired = _restore_lines(page, text_page, order_words=True) if logical else {}
    for block in data["blocks"]:
        corrected = repaired.get(block["number"])
        for index, row in enumerate(block.get("lines", ())):
            spans = row["spans"]
            if not spans or abs(row["dir"][1]) >= .25:
                continue
            size = max(span["size"] for span in spans)
            box = pymupdf.Rect(row["bbox"]) * page.rotation_matrix
            if logical:
                if corrected and corrected[index][0] != corrected[index][1]:
                    # A verified glyph cluster already has its internal letters in logical order.
                    text = corrected[index][1]
                else:
                    glyphs = [(c["bbox"][0], c["bbox"][2], c["c"]) for span in spans for c in span["chars"]]
                    native = "".join(c for _, _, c in glyphs)
                    text = visual_line(glyphs, size) if _ARABIC.search(native) or _LEADER_PAGE.search(native) else native
                # Some covers duplicate a line with invisible, overlaid glyphs.
                # Keep the first positioned occurrence.
                key = tuple(round(edge) for edge in (box.x0, box.y0, box.x1))
            else:
                text = "".join(span["text"] for span in spans)
                key = len(rows)
            rows.setdefault(key, (_clean(text), size, box.y0 / rect.height))
    return list(rows.values())


def _label(text: str) -> bool:
    return 2 <= len(text) <= 140 and "\ufffd" not in text and sum(ch.isalpha() for ch in text) >= 3


def _cover_title(page: pymupdf.Page) -> str:
    candidates = [
        (text, size, top) for text, size, top in _page_spans(page, logical=True)
        if .15 <= top <= .82 and size >= page.rect.height * .018 and _label(text)
        and not (_period(text) or _RELEASE.search(_key(text)) or _DATA.search(_key(text)) or _ISSUE.search(_key(text)))
    ]
    if not candidates:
        return ""
    title, size, top = max(candidates, key=lambda item: item[1])
    # Stacked title words are common on covers. Stay within the same script and title area.
    lines = [text for text, _, _ in sorted(
        (item for item in candidates if item[1] >= size * .72 and abs(item[2] - top) <= .15
         and bool(_ARABIC.search(item[0])) == bool(_ARABIC.search(title))), key=lambda item: item[2]
    )]
    result = " ".join(dict.fromkeys(lines))
    return result if _label(result) and len(result.split()) >= 2 else ""


def _visible_date_text(page: pymupdf.Page, *, logical: bool = False) -> str:
    """Ignore retired labels painted over by a later opaque rectangle."""
    paint = page.get_bboxlog()
    first_text = next((i for i, (kind, _) in enumerate(paint) if kind in {"fill-text", "stroke-text"}), len(paint))
    hidden = set()
    if any(kind == "fill-path" for kind, _ in paint[first_text:]):
        covers = [(path["seqno"], path["rect"]) for path in page.get_drawings()
                  if path["seqno"] > first_text and path.get("fill_opacity") == 1
                  and path["type"] in {"f", "fs"} and len(path["items"]) == 1 and path["items"][0][0] == "re"]
        if covers:
            visible, obscured = set(), set()
            for span in page.get_texttrace():
                later = [box for seq, box in covers if seq > span["seqno"] and box.intersects(pymupdf.Rect(span["bbox"]))]
                for code, _glyph, origin, bounds in span["chars"]:
                    store = obscured if any(box.contains(pymupdf.Rect(bounds)) for box in later) else visible
                    store.add((chr(code), tuple(round(v, 2) for v in origin)))
            hidden = obscured - visible
    if not hidden and not logical:
        return page.get_text(flags=_TEXT_FLAGS)

    lines = []
    for block in page.get_text("rawdict", flags=_TEXT_FLAGS)["blocks"]:
        for row in block.get("lines", ()):
            glyphs = [(glyph["bbox"][0], glyph["bbox"][2], glyph["c"])
                      for span in row["spans"] for glyph in span["chars"]
                      if (glyph["c"], tuple(round(v, 2) for v in glyph["origin"])) not in hidden]
            text = "".join(glyph[2] for glyph in glyphs)
            if logical and _ARABIC.search(text) and abs(row["dir"][1]) < .25:
                text = visual_line(glyphs, max(span["size"] for span in row["spans"]))
            lines.append(text)
    return "\n".join(lines)


def _publication(document: pymupdf.Document, embedded_title: str, *, identity: bool, dates: bool) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if identity and _label(embedded_title) and _key(embedded_title) not in {"untitled", "microsoft word", "document"}:
        fields["title"] = {"value": embedded_title, "source": "pdf_title"}

    repeated: dict[str, list[tuple[int, str]]] = {}
    for index in sorted({*range(min(8, len(document))), len(document) - 1}):
        page = document[index]
        number = index + 1
        raw = page.get_text(flags=_TEXT_FLAGS)
        lines = [_clean(line) for line in raw.splitlines() if line.strip()]
        if identity and "title" not in fields and index == 0 and (title := _cover_title(page)):
            fields["title"] = _field(title, number, title)
        if identity and "title" not in fields and index < 6 and (title_match := _QUOTED_TITLE.search(raw)):
            fields["title"] = _field(_clean(title_match[1]), number, title_match[0])

        if identity and "publisher" not in fields:
            for i, line in enumerate(lines):
                if statement := _PUBLISHER.search(_key(line)):
                    context = _key(" ".join(lines[i:i + 2]))[statement.end():]
                    agency = next((name for pattern, name in _AGENCIES if pattern.match(context)), "")
                    if not agency and ":" in statement[0]:
                        agency = line.partition(":")[2].strip()
                    if agency and _label(agency):
                        fields["publisher"] = _field(agency, number, " ".join(lines[i:i + 2]))
                        break

        if dates:
            text = _visible_date_text(page)
            cover, front = number in {1, len(document)}, index < _PUBLICATION_FRONT_PAGES
            evidence = _date_evidence(text, number, cover=cover, front=front)
            if (front or cover) and "copyright_date" not in evidence and _COPYRIGHT.search(_imprint_key(text)):
                # Some PDFs store Arabic date labels in visual order. Rebuild the
                # lines from the positioned glyphs before interpreting the imprint.
                logical = _visible_date_text(page, logical=True)
                if rights := _date_evidence(logical, number, cover=cover, front=front).get("copyright_date"):
                    evidence["copyright_date"] = rights
            for field, entry in evidence.items():
                existing = fields.get(field)
                if existing is None or (field == "publication_date" and (
                    _publication_refines(existing, entry) or (
                        _PUBLICATION_PRIORITY.get(entry.get("basis"), 2) > _PUBLICATION_PRIORITY.get(existing.get("basis"), 2)
                        and not _publication_refines(entry, existing)
                    )
                )):
                    fields[field] = entry

        if index < 3 or index == len(document) - 1:
            for line in lines:
                key = _key(line)
                if "issue" not in fields and (issue := _ISSUE.search(key)):
                    fields["issue"] = _field(issue[1], number, line)

        if identity and 0 < index < 8:
            for line in _lines(page):
                if line.visible[1] <= page.rect.height * .85:
                    continue
                label = re.sub(r"^\s*\d{1,3}(?!\d)\s*|\s*\b\d{1,3}\s*$", "", _clean(line.text)).strip()
                if _label(label) and _TITLE_WORDS.search(_key(label)) and not _period(label):
                    repeated.setdefault(_key(label), []).append((number, label))

    if "title" not in fields and repeated:
        references = max(repeated.values(), key=lambda entries: len({page for page, _ in entries}))
        if len({page for page, _ in references}) >= 2:
            number, label = references[0]
            fields["title"] = _field(label, number, label)
    _resolve_imprint(fields)
    return fields


def _contents_lines(page: pymupdf.Page) -> Iterable[_Line]:
    for block in page.get_text("rawdict", flags=_TEXT_FLAGS)["blocks"]:
        for row in block.get("lines", ()):
            glyphs = [(c["bbox"][0], c["bbox"][2], c["c"]) for span in row["spans"] for c in span["chars"]]
            native = "".join(c for _, _, c in glyphs)
            if not native.strip():
                continue
            text = native
            if re.search(r"[.·…]{3,}|/", native) or _ARABIC.search(native) and len(glyphs) > 40:
                text = visual_line(glyphs, max(span["size"] for span in row["spans"]))
            yield _Line(text, tuple(row["bbox"]), tuple(pymupdf.Rect(row["bbox"]) * page.rotation_matrix))


def _contents_rows(lines: Iterable[_Line]) -> list[tuple[str, int, int | None]]:
    rows: list[list[_Line]] = []
    for line in sorted(lines, key=lambda item: sum(item.visible[1::2]) / 2):
        if rows:
            previous = rows[-1][0].visible
            bounds = line.visible
            overlap = min(previous[3], bounds[3]) - max(previous[1], bounds[1])
            if overlap >= min(previous[3] - previous[1], bounds[3] - bounds[1]) * .55:
                rows[-1].append(line)
                continue
        rows.append([line])
    entries = []
    continuation = ""
    for row in rows:
        if any(_CONTENTS.fullmatch(_key(line.text)) for line in row):
            continue
        arabic = any(_ARABIC.search(line.text) for line in row)
        parts = [_clean(normalize_digits(part)) for line in sorted(row, key=lambda line: line.visible[0], reverse=arabic)
                 for part in line.text.splitlines() if part.strip()]
        text = " ".join(parts)
        if _INDEX_TABLES.search(_key(text)):
            break
        end = None
        if match := _LEADER_PAGE.search(text):
            number = int(match[1] or match[2])
            label = (text[:match.start()] + " " + text[match.end():]).strip(" .•·-:")
        else:
            folios = [part for part in parts if _PAGE_RANGE.fullmatch(part)]
            if len(folios) != 1 or len(parts) < 2:
                continuation = text.strip(" .•·-:") if "•" in text else ""
                continue
            number, *last = (int(n) for n in re.findall(r"\d+", folios[0]))
            end = last[0] if last and last[0] >= number else None
            label = " ".join(part for part in parts if part != folios[0]).strip(" .•·-:")
        if continuation:
            label = continuation + " " + label
            continuation = ""
        if number and _label(label):
            entries.append((_clean(label), number, end))
    return entries


def _contents(document: pymupdf.Document, title: str, selected_pages: set[int]) -> list[dict[str, Any]]:
    outline = PdfDocumentOutline(document)
    entries = [
        {"title": _clean(entry.title), "kind": entry.kind, "depth": entry.depth, "source_page": entry.host_page,
         "printed_page" if outline.uses_printed_contents else "page": entry.target,
         "source": "printed_contents" if outline.uses_printed_contents else "bookmark",
         **({"number": match[1]} if (match := _HEADING_NUMBER.match(_key(entry.label))) else {})}
        for entry in outline.entries if _key(entry.title) not in _GENERIC_BOOKMARKS and _key(entry.title) != _key(title)
    ]
    if entries:
        return entries

    for index in range(min(len(document), 12)):
        page = document[index]
        lines = _lines(page)
        if any(_CONTENTS.fullmatch(_key(line.text)) for line in lines):
            rows = _contents_rows(_contents_lines(page))
            if len(rows) >= 2:
                entries.extend({"title": label, "kind": "section", "depth": 1, "printed_page": page,
                                **({"printed_page_end": end} if end else {}),
                                "source_page": index + 1, "source": "printed_contents"} for label, page, end in rows)
    if entries:
        return list({(_key(entry["title"]), entry["printed_page"]): entry for entry in entries}.values())

    seen = {_key(title)}
    for number in sorted(selected_pages)[:64]:
        if number < 2 or number == len(document):
            continue
        spans = _page_spans(document[number - 1], logical=True)
        if len(spans) < 3:
            continue
        typical = median(size for _, size, _ in spans)
        top = [(text, size, y) for text, size, y in spans if .025 <= y <= .2 and size >= typical * 1.20
               and _label(text) and 2 <= len(text.split()) <= 14 and not (_period(text) or _CONTENTS.fullmatch(_key(text)))]
        if not top:
            continue
        label, _, _ = max(top, key=lambda item: (item[1], -item[2]))
        key = _key(label)
        if key not in seen:
            entries.append({"title": label, "kind": "chapter" if _CHAPTER.match(key) else "section",
                            "depth": 1, "page": number, "source_page": number,
                            "source": "page_heading"})
            seen.add(key)
    return entries


PUBLICATION_IDENTITY = frozenset({"title", "publisher", "issue"})
PUBLICATION_DATES = frozenset({*_DATE_FIELDS, "copyright_date"})


def describe_pdf(
    document: pymupdf.Document, embedded_title: str, selected_pages: set[int], *,
    read: Callable[[pymupdf.Page, int, PublicationRegion | None], str] | None = None, prior_ocr: dict[int, str] | None = None,
    identity: bool = True, dates: bool = True, contents: bool = True,
) -> dict[str, Any]:
    """Use cover and imprint evidence for dates, and keep contents page numbers in their original numbering."""
    if not len(document):
        return {}
    profile: dict[str, Any] = {}
    title = embedded_title
    if identity or dates:
        publication = _publication(document, embedded_title, identity=identity, dates=dates)
        if dates and read is not None:
            _recover_dates(document, publication, selected_pages, read, prior_ocr or {})
        keep = (PUBLICATION_IDENTITY if identity else set()) | (PUBLICATION_DATES if dates else set())
        profile["publication"] = {key: value for key, value in publication.items() if key in keep}
        title = publication.get("title", {}).get("value", embedded_title)
    if contents:
        profile["contents"] = _contents(document, title, selected_pages)
    return profile
