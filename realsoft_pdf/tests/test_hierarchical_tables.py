from __future__ import annotations

import pytest

from realsoft_pdf import Block, Page, ParseResult, Table


def _page(n: int, heading: str, rows: list[list[str]], year: str = "2025", unit: str = "Ton") -> Page:
    header = ["Region/Country", "%", year, "%", "2024", "المنطقة / الدولة"]
    table = Table(n, f"t{n}", None, "", [header, *rows], 1, [], f"{n}.csv")
    return Page(n - 1, "", "extracted", [Block(n, "h", None, heading), Block(n, "u", None, unit, role="unit"), table])


def _first() -> Page:
    return _page(
        1,
        "7 - 10\nImports",
        [
            ["1 North", "60", "60", "50", "200", "١ الشمال"],
            ["A) Group", "100", "60", "100", "200", "أ) مجموعة"],
            ["1 . Town", "100", "60", "100", "200", "١. بلدة"],
        ],
    )


def _last(total: str = "400") -> list[list[str]]:
    return [
        ["2 South", "40", "40", "50", "200", "٢ الجنوب"],
        ["1. City", "100", "40", "100", "200", "١. مدينة"],
        ["Total", "100", "100", "100", total, "الجملة"],
    ]


def test_only_group_rows_count_and_descendants_preserve_source_context() -> None:
    doc = ParseResult([_first(), _page(2, "تابع Contd. ٧ - ١٠", _last())]).pre_ingest()
    first, last = doc.tables
    assert not last["requires_review"]
    assert [c["target"] for c in last["checks"]] == [[3, 2], [3, 4]]
    for check in last["checks"]:
        col = check["target"][1]
        assert check["rule"] == "hierarchical_column_total"
        assert check["operands"] == [[1, col]]
        assert check["prior_operands"] == [{"table_id": first["id"], "page": 1, "operands": [[1, col]]}]
        assert check["status"] == "exact"
    town = next(f for f in doc.table_facts if f["table_id"] == first["id"] and f["row"] == 3 and f["column"] == 2)
    assert town["ancestor_rows"] == [1, 2]
    assert "arithmetic_status" not in town
    passage = next(p for p in doc.retrieval_passages() if p["id"] == town["passage_id"])
    assert "1 North" in passage["text"] and "A) Group" in passage["text"]
    assert "الشمال" in passage["text"] and "مجموعة" in passage["text"]
    assert not any("ancestor_rows" in p for p in doc.passages if p.get("table_id") == last["id"] and p["row"] == 3)


def test_one_unit_discrepancy_holds_operands_on_both_pages_and_keeps_other_years() -> None:
    doc = ParseResult([_first(), _page(2, "Continued 7-10", _last("401"))]).pre_ingest()
    last = doc.tables[-1]
    assert last["review_reasons"] == ["arithmetic_mismatch"]
    assert [c["status"] for c in last["checks"]] == ["exact", "mismatch"]
    assert last["checks"][1]["expected"] == "400"
    assert last["cells"][3][4] == last["checks"][1]["observed"] == "401"
    first = doc.tables[0]
    assert first["requires_review"] and first["linked_checks"][1]["table_id"] == last["id"]
    assert first["row_quality"][0]["excluded_columns"] == [3, 4]
    for t, row in [(first, 1), (last, 1), (last, 3)]:
        facts = [f for f in doc.table_facts if f["table_id"] == t["id"] and f["row"] == row]
        assert {f["column"] for f in facts} == {0, 1, 2, 5}
        assert facts[2]["arithmetic_status"] == "exact"
        p = next(p for p in doc.retrieval_passages() if p["id"] == facts[0]["passage_id"])
        assert "2024" not in p["text"] and "401" not in p["text"]
    assert any(f["table_id"] == last["id"] and f["row"] == 2 and f["column"] == 4 for f in doc.table_facts)


@pytest.mark.parametrize(
    ("n", "heading", "year", "unit"),
    [
        (2, "Other", "2025", "Ton"),
        (2, "Contd. 8-10", "2025", "Ton"),
        (2, "Contd. 7-10", "2023", "Ton"),
        (2, "Contd. 7-10", "2025", "Kg"),
        (3, "Contd. 7-10", "2025", "Ton"),
    ],
)
def test_incompatible_continuations_never_use_previous_rows(n: int, heading: str, year: str, unit: str) -> None:
    last = ParseResult([_first(), _page(n, heading, _last(), year, unit)]).pre_ingest().tables[-1]
    assert last["requires_review"] and not last["checks"]


@pytest.mark.parametrize(("column", "value"), [(0, "3 South"), (0, "1 South"), (5, "٣ الجنوب"), (2, "-")])
def test_ambiguous_or_incomplete_groups_stay_out_of_retrieval(column: int, value: str) -> None:
    rows = _last()
    rows[0][column] = value
    last = ParseResult([_first(), _page(2, "تابع 7-10", rows)]).pre_ingest().tables[-1]
    assert last["requires_review"]
    assert not any(c["rule"] == "column_total" for c in last["checks"])


def test_three_pages_keep_original_row_and_table_addresses() -> None:
    middle = _page(2, "تابع 7-10", _last()[:-1])
    third = _page(
        3,
        "Contd. 7-10",
        [
            ["3 East", "0", "0", "0", "0", "٣ الشرق"],
            ["1. Town", "0", "0", "0", "0", "١. بلدة"],
            _last()[-1],
        ],
    )
    doc = ParseResult([_first(), middle, third]).pre_ingest()
    assert not any(t["requires_review"] for t in doc.tables)
    check = doc.tables[-1]["checks"][0]
    assert [p["table_id"] for p in check["prior_operands"]] == [t["id"] for t in doc.tables[:2]]
    assert check["expected"] == "100"


def test_arabic_hierarchy_on_one_page_excludes_rates_and_prices() -> None:
    rows = [
        ["المنطقة / الدولة", "٢٠٢٥", "سعر", "نسبة"],
        ["١ الشمال", "٢٫٥", "50", "25"],
        ["١. بلدة", "٢٫٥", "50", "100"],
        ["٢ الجنوب", "٧٫٥", "60", "75"],
        ["١. مدينة", "٧٫٥", "60", "100"],
        ["المجموع", "١٠٫٠", "55", "100"],
    ]
    table = Table(1, "t", None, "", rows, 1, [], "t.csv")
    result = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    (check,) = result.tables[0]["checks"]
    assert check["operands"] == [[1, 1], [3, 1]]
    assert check["status"] == "exact" and not result.tables[0]["requires_review"]


def _flat(n: int, title: str, *, total: bool = False, unit: str = "Ton") -> Page:
    rows = [["Item", "2025", "2024"], [f"A{n}", "1", "10"], [f"B{n}", "2", "20"]]
    if total:
        rows.append(["Total", "9", "90"])
    table = Table(n, f"t{n}", None, "", rows, 1, [], "t.csv")
    return Page(n - 1, "", "extracted", [Block(n, "h", None, title), Block(n, "u", None, unit, role="unit"), table])


def test_flat_total_uses_every_explicit_part_once() -> None:
    pages = [_flat(1, "8-2 Sales"), _flat(2, "Contd. 8-2"), _flat(3, "تابع 8-2", total=True)]
    doc = ParseResult(pages).pre_ingest()
    last = doc.tables[-1]
    assert not last["requires_review"]
    assert [c["expected"] for c in last["checks"]] == ["9", "90"]
    for check in last["checks"]:
        assert [p["page"] for p in check["prior_operands"]] == [1, 2]


@pytest.mark.parametrize(("title", "unit"), [("Contd. 1-9", "Ton"), ("تابع 8-2", "Kg")])
def test_flat_total_rejects_accidental_match_with_another_table(title: str, unit: str) -> None:
    first = _flat(1, "8-2 Sales")
    first.tables[0].cells[1][1:] = ["4", "40"]
    last = _flat(2, title, total=True, unit=unit)
    doc = ParseResult([first, last]).pre_ingest()
    assert doc.tables[-1]["requires_review"]
    assert not any(c.get("prior_operands") for c in doc.tables[-1]["checks"])


def test_hierarchical_total_alone_can_finish_a_series() -> None:
    last = _page(3, "تابع 7-10", [_last()[-1]])
    result = ParseResult([_first(), _page(2, "تابع 7-10", _last()[:-1]), last]).pre_ingest()
    checks = result.tables[-1]["checks"]
    assert [c["expected"] for c in checks] == ["100", "400"]
    assert all(not c["operands"] and c["status"] == "exact" for c in checks)


def test_orphan_total_never_inherits_a_different_table() -> None:
    result = ParseResult([_first(), _page(2, "تابع 9-10", [_last()[-1]])]).pre_ingest()
    assert result.tables[-1]["review_reasons"] == ["unverified_continuation"]


def test_rate_caption_on_first_page_prevents_summing_continued_values() -> None:
    first = _first()
    first.blocks[0] = Block(1, "title", None, "7 - 10\nAnnual rates")
    result = ParseResult([first, _page(2, "Contd. 7-10", _last())]).pre_ingest()
    assert not result.tables[-1]["checks"]
    assert result.tables[-1]["hierarchy"]["non_additive"]


def test_previously_rejected_part_cannot_be_reused() -> None:
    first = _first()
    first.tables[0].cells[1][2] = "10 20 30"
    doc = ParseResult([first, _page(2, "Contd. 7-10", _last())]).pre_ingest()
    assert all(t["requires_review"] for t in doc.tables)
    assert doc.tables[-1]["review_scope"] == "table"
    assert all(f["table_id"] == doc.tables[0]["id"] for f in doc.table_facts)
    assert not any("10 20 30" in p["text"] for p in doc.retrieval_passages())


@pytest.mark.parametrize("total", ["6", "7"])
def test_numbered_flat_table_can_end_with_a_single_measure_and_total_only(total: str) -> None:
    pages = []
    for n, heading, rows in (
        (1, "4-2 Sales", [["A", "1"], ["B", "2"]]),
        (2, "تابع 4-2", [["C", "3"]]),
        (3, "Continued 4-2", [["Total", total]]),
    ):
        table = Table(n, f"t{n}", None, "", [["Item", "2025"], *rows], 1, [], f"{n}.csv")
        pages.append(Page(n - 1, "", "extracted", [Block(n, "h", None, heading), table]))
    last = ParseResult(pages).pre_ingest().tables[-1]
    (check,) = last["checks"]
    assert check["expected"] == "6" and not check["operands"]
    assert [p["operands"] for p in check["prior_operands"]] == [[[1, 1], [2, 1]], [[1, 1]]]
    assert last["requires_review"] == (total != "6")
