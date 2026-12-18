"""The same evidence paths must work across publishers, currencies and languages."""

import pymupdf
import pytest
from babel.numbers import get_currency_name

from realsoft_pdf import Block, Page, ParseResult, Table, parse
from realsoft_pdf.chart_review import point_audit
from realsoft_pdf.evidence_chunks import _AMOUNT
from realsoft_pdf.evidence_text import sentence_spans
from realsoft_pdf.resources import CURRENCIES
from realsoft_pdf.semantic_facts import Unit, _unit, printed_currency
from realsoft_pdf.statistical_checks import column_context

CASES = [
    ("OMR", "Omani", "عمانيون", "ريال عماني", "ر.ع.", "R.O."),
    ("QAR", "Qatari", "قطريون", "ريال قطري", "ر.ق.", "Q.R."),
    ("SAR", "Saudi", "سعوديون", "ريال سعودي", "ر.س.", "S.R."),
    ("KWD", "Kuwaiti", "كويتيون", "دينار كويتي", "د.ك.", "K.D."),
    ("JOD", "Jordanian", "أردنيون", "دينار أردني", "د.أ.", "J.D."),
]


@pytest.mark.parametrize("code,name,plural,money,symbol,initials", CASES)
def test_currency_and_people_are_distinct(
    code: str, name: str, plural: str, money: str, symbol: str, initials: str
) -> None:
    group = column_context([name])["nationality"]
    assert group.startswith(name) and column_context([plural]) == {"nationality": group}
    for label in (f"غير {plural[:-2]}ين", f"Non-{name}"):
        assert column_context([label])["nationality"] == "Expatriate"
    for s in (code, money, symbol, initials):
        assert _unit(s) == Unit(code, 1)
        assert "nationality" not in column_context([s])
        assert _AMOUNT.fullmatch(f"35 مليون {s}")
    assert _unit(f"مليون {symbol}\nMn. {initials}") == Unit(code, 10**6)
    sentence = f"القيمة 10 {symbol.replace('.', '. ').strip()} هذا العام."
    assert list(sentence_spans(sentence, ["ar"])) == [(0, len(sentence))]
    # Test the exported evidence, not only the recognition helper.
    rows = [["Item", "2022", "2023"], ["A", "17", "21"]]
    grid = Table(1, "grid", None, "", rows, 1, [], "t.csv")
    unit = Block(1, "u", None, f"مليون {symbol}\nMn. {initials}", role="unit")
    doc = ParseResult([Page(0, "", "extracted", [unit, grid])]).pre_ingest()
    value = next(f for f in doc.table_facts if f["value"] == "17")
    assert value["currency"] == code and value["unit_en"] == f"million {code}"
    assert value["normalized_value"] == "17000000" and "nationality" not in value


@pytest.mark.parametrize("code", [row[0] for row in CASES] + ["EUR", "JPY", "CAD"])
def test_pdf_table_currency_from_column_only(code: str) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for x in (50, 200, 370):
            page.draw_line((x, 50), (x, 140))
        for y in (50, 80, 110, 140):
            page.draw_line((50, y), (370, y))
        for y, row in enumerate([["Item", f"Revenue (million {code})"], ["Alpha", "17"], ["Beta", "32"]]):
            for x, value in zip((57, 207), row):
                page.insert_text((x, 70 + 30 * y), value)
        result = parse(pdf.tobytes(), file_suffix="pdf").pre_ingest()
    facts = [f for f in result.table_facts if "numeric_value" in f]
    assert [(f["currency"], f["normalized_value"]) for f in facts] == [(code, "17000000"), (code, "32000000")]


@pytest.mark.parametrize(
    "positive,negative,valid",
    [
        ("Qatari", "Non-Qatari", True),
        ("أردنيون", "غير الأردنيين", True),
        ("Citizens", "Non-citizens", True),
        ("Canadian", "Non-Jordanian", False),
        ("Emirati", "Kuwaiti", False),
    ],
)
def test_only_complementary_groups_support_a_graph_total(positive: str, negative: str, valid: bool) -> None:
    paths = [["Age Group"]] + [
        [g, field] for g in ("Grand Total", negative, positive) for field in ("Total", "Female", "Male")
    ]
    rows = [["Age Group", *(["Total", "Female", "Male"] * 3)], ["18-20", "12", "6", "6", "7", "3", "4", "5", "3", "2"]]
    grid = Table(1, "t", None, "", rows, 1, paths, "t.csv")
    doc = ParseResult([Page(0, "", "extracted", [grid])]).pre_ingest()
    total = next(f for f in doc.table_facts if f["value"] == "12")
    parts = doc.related_facts(total["id"], "components", rule="nationality_total")
    assert [f["value"] for f in parts] == (["7", "5"] if valid else [])


def test_cldr_names_match_their_iso_codes() -> None:
    for code in CURRENCIES:
        for lang in ("ar", "en"):
            assert _unit(get_currency_name(code, locale=lang)) == Unit(code, 1)


def test_ambiguous_or_unwitnessed_units_are_not_guessed() -> None:
    for label in ("$", "ريال", "دينار", "all", "try", "QAR / SAR", "KWD + USD", "USD million USD billion"):
        assert _unit(label) is None
    assert _unit("مليون ريال عُماني") == Unit("OMR", 10**6)
    assert _AMOUNT.fullmatch("٣ مليون ريال قَطَري")
    assert _unit("د.إ.") == Unit("AED", 1)
    assert _unit("د.أ.") == Unit("JOD", 1)
    assert column_context(["السعودية\nSaudi\nArabia"]) == {}
    assert column_context(["السعودية"]) == {}
    assert column_context(["Saudi\nArabia"]) == {}
    assert column_context(["Qatar"]) == {}
    assert column_context(["Omani Rial"]) == {}
    assert column_context(["Saudi Riyals"]) == {}
    assert printed_currency("ألف دينار كويتي")[1] == Unit("KWD", 1000)
    assert printed_currency("thousand USD and million USD") is None


def test_scale_comparison_requires_one_currency() -> None:
    chart = {
        "categories": ["2021", "2022", "2023"],
        "series": [{"label": "Costs", "estimates": [12, 13, 14], "resolution": 0.5}],
    }
    fig = {"page": 1, "text": "Costs billion CAD", "chart_data": chart}
    table = {
        "page": 3,
        "requires_review": False,
        "locator": "a",
        "id": "a",
        "caption_text": ["thousand CAD"],
        "cells": [["Costs", "12000000", "13000000", "14000000"]],
        "column_paths": [["Item"], ["2021"], ["2022"], ["2023"]],
    }
    assert point_audit(fig, [table])["counts"] == {"consistent": 3}
    table["caption_text"] = ["thousand USD"]
    assert point_audit(fig, [table])["counts"] == {"unsupported": 3}
