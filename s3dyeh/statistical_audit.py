"""Bind full-page double readings to exact cells before analytics and search."""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from typing import TYPE_CHECKING

from .currencies import currency_code, currency_label

if TYPE_CHECKING:
    from .pdf import ParseResult
    from .pre_ingestion import PreIngestionDocument


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def number(value: str) -> Decimal:
    text = str(value).strip().replace("−", "-").replace("–", "-").rstrip("%٪")
    if not re.fullmatch(r"[+-]?\d+(?:[,٬،]\d{3})*(?:\.\d+)?", text):
        raise ValueError(f"Invalid measurement {value!r}")
    return Decimal(re.sub("[,٬،]", "", text))


_UNITS = {
    "%": ("percent", "%"),
    "count": ("count", "عدد"),
    "persons": ("count", "شخص"),
    "guests": ("count", "نزيل"),
    "index points": ("index", "نقطة مؤشر"),
    "rate": ("rate", "معدل"),
    "weight": ("weight", "وزن"),
    "GWh": ("GWh", "جيجاواط ساعة"),
    "Mbps": ("data_rate", "ميجابت في الثانية"),
    "tons": ("ton", "طن"),
    "metric tons": ("ton", "طن متري"),
    "barrels": ("barrel", "برميل"),
    "barrels per day": ("flow", "برميل يوميًا"),
    "US$/barrel": ("price", "دولار أمريكي للبرميل"),
    "securities": ("count", "ورقة مالية"),
    "cubic metres": ("volume", "متر مكعب"),
}
_SCALES = {"thousand": (1000, "ألف"), "million": (1000000, "مليون"), "billion": (1000000000, "مليار")}


def unit_fields(label: str, value: str) -> dict:
    label = re.sub(r"^Mn\.? ", "million ", label)
    label = {"No.": "count"}.get(label, label).replace("m³", "cubic metres")
    scale, prefix = 1, ""
    base = label
    for key, (factor, ar) in _SCALES.items():
        if label.startswith(key + " "):
            scale, prefix, base = factor, ar + " ", label[len(key) + 1 :]
            break
    currency = currency_code(base)
    if currency:
        kind = "currency"
        desc = currency_label(currency, "ar")
    elif base in _UNITS:
        kind, desc = _UNITS[base]
    else:
        raise ValueError(f"Unknown statistical unit {label!r}")
    if scale != 1 and base in {"%", "weight", "index points", "rate"}:
        raise ValueError(f"Unknown statistical unit {label!r}")
    return dict(
        unit_kind=kind,
        unit=prefix + desc,
        unit_ar=prefix + desc,
        unit_en=label,
        unit_source="full_page_audit",
        scale=scale,
        normalized_value=format(number(value) * scale, "f"),
        **({"currency": currency} if kind == "currency" else {}),
    )


def bind_cell(fact: dict, cell: dict) -> None:
    if number(fact["numeric_value"]) != number(cell["readback"]):
        raise ValueError(f"Value mismatch at {fact['id']}")
    period = cell["period_label"]
    years = {int(v) for v in re.findall(r"\b(?:19|20)\d\d\b", period)}
    if not cell["indicator"].strip() or (not years and cell["unit"] != "weight"):
        raise ValueError(f"Missing axes at {fact['id']}")
    if fact.get("year") and fact["year"] not in years:
        raise ValueError(f"Year mismatch at {fact['id']}")
    if fact["value"].strip().endswith(("%", "٪")) and cell["unit"] != "%":
        raise ValueError(f"Unit mismatch at {fact['id']}")
    fields = unit_fields(cell["unit"], fact["numeric_value"])
    fact.pop("currency", None)
    fact.pop("year", None)
    if len(years) == 1 and " vs " not in period:
        fact["year"] = next(iter(years))
    fact.update(
        fields,
        indicator=cell["indicator"],
        period_label=period,
        audit_method="full_page_and_pdfium",
        audit_value=cell["readback"],
    )
    if not fact.get("subject_ar") and not fact.get("subject_en") and cell.get("label"):
        fact["subject_en"] = cell["label"]
    if "direction_check" in cell:
        fact["direction_check"] = cell["direction_check"]
        fact["original_subject_en"] = fact.get("subject_en", "")
        fact["subject_en"] = cell["indicator"]


def apply_audits(doc: ParseResult, out: PreIngestionDocument) -> None:
    tables = {t["id"]: t for t in out.tables}
    by_table = {}
    for f in out.table_facts:
        if "numeric_value" in f:
            by_table.setdefault(f["table_id"], []).append(f)
    count = 0
    for page in doc.pages:
        audit = page.processing.get("statistical_audit")
        if not audit:
            continue
        if audit["document"] != doc.document_id or digest(audit["tables"]) != audit["digest"]:
            raise ValueError("Statistical audit does not match source")
        seen = set()
        for tid, table in tables.items():
            if table["page"] != page.page_idx + 1 or not by_table.get(tid):
                continue
            key = table["locator"]
            part = audit["tables"].get(key)
            if not part or part["grid"] != digest(table["cells"]):
                raise ValueError(f"Stale statistical audit for {key}")
            seen.add(key)
            remaining = dict(part["cells"])
            for fact in by_table[tid]:
                pos = f"{fact['row']},{fact['column']}"
                if pos not in remaining:
                    raise ValueError(f"Unverified or duplicate cell {key}/{pos}")
                bind_cell(fact, remaining.pop(pos))
                if table.get("caption_text"):
                    fact["indicator_context"] = " ".join(table["caption_text"])
                count += 1
            if remaining:
                raise ValueError(f"Missing audited cells at {key}")
        if seen != set(audit["tables"]):
            raise ValueError("Incomplete audited table set")
    if count:
        out.document["audited_cells"] = count
