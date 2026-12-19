from types import SimpleNamespace

import pytest

from realsoft_pdf.pdf import Table
from realsoft_pdf.review_resolution import matched_months, split_label_spans
from realsoft_pdf.statistical_audit import apply_audits, bind_cell, digest, unit_fields


def test_percentage_overrides_money_and_keeps_both_dates() -> None:
    f = dict(id="a", currency="OMR", scale=1000000, value="-2.0%", numeric_value="-2.0")
    bind_cell(f, dict(indicator="Change", period_label="2026-Q1 vs 2025-Q1", unit="%", readback="-2"))
    assert "currency" not in f and "year" not in f
    assert f["unit_kind"] == "percent" and f["normalized_value"] == "-2.0"
    assert unit_fields("Mn. R.O.", "1,000")["normalized_value"] == "1000000000"
    assert unit_fields("rate", "5")["unit_ar"] == "معدل"
    assert unit_fields("index points", "113.5")["scale"] == 1


@pytest.mark.parametrize(
    "bad", [dict(readback="-7"), dict(period_label="-"), dict(unit="rate"), dict(unit="unknown"), dict(indicator="")]
)
def test_inconsistent_cell_fails_closed(bad: dict) -> None:
    cell = dict(indicator="A", period_label="2026-07", unit="%", readback="7")
    with pytest.raises(ValueError):
        bind_cell(dict(id="a", value="7%", numeric_value="7"), cell | bad)


def test_reject_relabelled_grid() -> None:
    parts = {"t": dict(grid=digest([["label", "2025"]]), cells={})}
    proof = dict(document="x", digest=digest(parts), tables=parts)
    doc = SimpleNamespace(document_id="x", pages=[SimpleNamespace(page_idx=0, processing={"statistical_audit": proof})])
    out = SimpleNamespace(
        tables=[dict(id="t", locator="t", page=1, cells=[["label", "2026"]])],
        table_facts=[dict(table_id="t", numeric_value="5")],
    )
    with pytest.raises(ValueError, match="Stale"):
        apply_audits(doc, out)


def test_merged_edge_label_needs_numeric_confirmation() -> None:
    cells = [["Item", "2025", "البيان"], ["A", "10", "أ"], ["B", "20", "ب"], ["Total", "المجموع\n30", ""]]
    table = Table(1, "t", None, "original", cells, 1, [], "test", cell_spans=[[3, 1, 1, 2]])
    assert split_label_spans(table, {(3, 1): "15"}) is table
    fixed = split_label_spans(table, {(3, 1): "30"})
    assert fixed.cells[-1] == ["Total", "30", "المجموع"]
    assert fixed.cell_spans == [] and table.cells[-1][2] == ""


def test_chart_must_agree_for_every_month_and_subgroup() -> None:
    panel = dict(headers=["Item", "Feb 2026", "Mar 2026"], rows=[["عدد الوثائق", "10", "20"]])
    rows = [
        dict(subject_ar="الوثائق (عدد)", period_label="2026-0" + str(i), unit="count", ref=str(i), readback=str(v))
        for i, v in [(2, 10), (3, 20)]
    ]
    assert matched_months(panel, rows) == ["2", "3"]
    assert not matched_months(panel, rows + [rows[0]])
    assert not matched_months(panel, rows[1:])
    rows[0]["subject_ar"] = "الوثائق الخاصة (عدد)"
    assert not matched_months(panel, rows)
