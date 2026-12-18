"""Integration checks for statistical page geometry and query-time labels."""

import pymupdf
import pytest

from realsoft_pdf import Page, ParseResult, Table
from realsoft_pdf.printed_text import Ink, physical_lines
from realsoft_pdf.ruled_tables import Rule, _merged_edge_labels, _separate_notes, printed_grids
from realsoft_pdf.statistical_checks import distribution_columns


def _document(cells: list[list[str]], spans: list[list[int]] | None = None) -> ParseResult:
    table = Table(1, "t", None, "", cells, 1, [], "t.csv", cell_spans=spans or [])
    return ParseResult([Page(0, "", "extracted", [table])])


def test_independently_normalized_shares_are_checked_by_column() -> None:
    rows = [
        ["Occupation", "Total", "Female", "Male"],
        ["Trade", "12.2", "9.2", "15.2"],
        ["Industry", "54.8", "60.0", "49.6"],
        ["Other", "33.0", "30.8", "35.2"],
        ["Total", "100.0", "100.0", "100.0"],
    ]
    result = _document(rows).pre_ingest()
    assert result.tables[0]["distribution_columns"] == [1, 2, 3]
    assert [c["rule"] for c in result.tables[0]["checks"]] == ["column_total"] * 3
    assert result.quality_report["arithmetic_checks"] == {"exact": 3}
    (fact,) = result.search_facts("Industry Female")
    assert fact["numeric_value"] == "60.0" and fact["unit_kind"] == "percent"
    rows[1][2] = "5.2"
    bad = _document(rows).pre_ingest()
    assert bad.tables[0]["requires_review"] and "distribution_columns" not in bad.tables[0]
    assert not bad.search_facts("Trade Female")


def test_counts_and_incomplete_distributions_still_require_review() -> None:
    rows = [
        ["Field", "Total", "Female", "Male"],
        ["A", "40", "30", "50"],
        ["B", "40", "50", "30"],
        ["C", "20", "20", "20"],
        ["Total", "100", "100", "100"],
    ]
    paths = [[s] for s in rows[0]]
    assert not distribution_columns(rows, paths, [1, 2, 3, 4])
    assert _document(rows).pre_ingest().tables[0]["requires_review"]
    rows[2].pop()
    assert not distribution_columns(rows, paths, [1, 2, 3, 4])


def test_partial_rules_bind_a_centered_group_label_to_all_three_rows() -> None:
    rows = [
        ["1", "4", "Public", ""],
        ["2", "5", "Private", "Beds"],
        ["3", "9", "Both", ""],
        ["3", "1", "Public", ""],
        ["6", "2", "Private", "Staff"],
        ["9", "3", "Both", ""],
    ]
    borders = [Rule(y, 0, 160 if y in (0, 60, 120) else 120) for y in range(0, 121, 20)]
    spans = _merged_edge_labels(rows, [10, 30, 50, 70, 90, 110], [0, 40, 80, 120, 160], borders, 10, 1)
    assert spans == [[1, 3, 3, 1], [4, 3, 3, 1]]
    evidence = _document([["2024", "2023", "Sector", "Item"], *rows], spans).pre_ingest()
    (fact,) = evidence.search_facts("Staff Private 2023")
    assert fact["value"] == "2"
    assert [(q["row"], q["value"]) for q in fact["row_labels"]] == [(5, "Private"), (4, "Staff")]
    assert not evidence.search_facts("Beds Staff 2023")
    assert not _merged_edge_labels(rows, [10, 30, 50, 70, 90, 110], [0, 40, 80, 120, 160], [], 10, 1)


def test_inferred_label_never_replaces_an_opposite_language_or_treats_a_note_as_a_name() -> None:
    rows = [
        ["Service", "2024", "المنشأة"],
        ["West", "14", "غرب"],
        ["East", "6", "شرق"],
        ["", "2", "شمال"],
        ["South", "27", "جنوب"],
    ]
    ev = _document(rows).pre_ingest()
    (fact,) = ev.search_facts("East 2024")
    assert ev.search_facts("شرق 2024") == [fact]
    assert {f["value"] for f in fact["row_labels"]} == {"East", "شرق"}
    data = [["2024", "Remarks"], ["5", "First"], ["2", "Second"], ["1", "Third"]]
    assert "inferred_label_columns" not in _document(data).pre_ingest().tables[0]


@pytest.mark.parametrize(
    "raised,footnote,total,expected",
    [
        (True, True, "111", "101"),
        (False, True, "111", "2 101"),
        (True, False, "111", "2 101"),
        (True, True, "110", "2 101"),
    ],
)
def test_separating_note_needs_position_reference_and_sum(
    raised: bool, footnote: bool, total: str, expected: str
) -> None:
    cells = [["2024", "Site"], ["2 101", "A"], ["10", "B"], [total, "Total"]]
    line = [Ink(2, 6, 17 if raised else 20, 6 if raised else 10, "2", "f", 1)]
    line.extend(Ink(10 + i * 5, 15 + i * 5, 20, 10, ch, "f", 2) for i, ch in enumerate("101"))
    notes = [[Ink(0, 40, 55, 9, "2 Revised", "f", 1)]] if footnote else []
    result = _separate_notes(
        cells, 1, [(20, line, cells[1].copy())], [Rule(0, 0, 50), Rule(40, 0, 50), Rule(80, 0, 50)], notes, 50
    )
    assert cells[1][0] == expected
    assert result == ({"1:0": "2 Revised"} if expected == "101" else {})


def test_filled_rectangles_and_nested_padding_yield_distinct_year_columns() -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=300)
        for i, row in enumerate(
            [["2024", "2023", "Site"], ["12", "31", "North"], ["0", "56", "South"], ["79", "82", "West"]]
        ):
            top = 20 + i * 25
            for j, s in enumerate(row):
                x = 20 + 80 * j
                page.draw_rect((x, top, x + 80, top + 25), color=None, fill=(0.8, 0.8, 0.8))
                page.draw_rect((x + 7, top + 4, x + 73, top + 20), color=None, fill=(0.8, 0.8, 0.8))
                page.insert_text((x + 10, top + 16), s, fontsize=10)
        matrix, lines, _ = physical_lines(page)
        (grid,) = printed_grids(page, matrix, lines)
        assert grid.paths == [["2024"], ["2023"], ["Site"]]
        assert grid.cells[2] == ["0", "56", "South"]


def test_style_change_resolves_a_wrap_between_two_numeric_rows() -> None:
    from realsoft_pdf.cell_assignment import row_groups

    lines = [(10, ["First", "4", "أول"]), (15, ["Office", "", ""]), (20, ["Second", "7", "ثاني"])]
    bands = [0, 0, 0]
    assert row_groups(lines, 10, bands) is None
    styles = [("bold", "a"), ("bold", ""), ("regular", "b")]
    assert row_groups(lines, 10, bands, styles) == [(0, 2), (2, 3)]
    assert row_groups(lines, 10, bands, styles[::-1]) == [(0, 1), (1, 3)]


def test_repeated_categories_under_wrapped_indicators_keep_distinct_context() -> None:
    rows = [
        ["Item", "2024", "2023"],
        ["Teachers", "", ""],
        ["by school", "", ""],
        ["Primary", "6", "7"],
        ["Middle", "8", "9"],
        ["Secondary", "10", "11"],
        ["Students", "", ""],
        ["Primary", "104", "105"],
        ["Middle", "106", "107"],
        ["Secondary", "108", "109"],
        ["Other", "1", "2"],
    ]
    facts = _document(rows).pre_ingest().table_facts
    labels = {
        f["value"]: [x["value"] for x in f.get("section_labels", [])]
        for f in facts if "numeric_value" in f
    }
    assert labels["6"] == ["Teachers", "by school"]
    assert labels["104"] == ["Students"]
    assert not labels["1"]


def test_merged_unrecognized_dimension_does_not_leak_into_next_group() -> None:
    rows = [
        ["2024", "2023", "Sector", "Locality"],
        ["7", "6", "Public", "North"],
        ["8", "3", "Private", ""],
        ["3", "1", "Public", "West"],
        ["9", "4", "Private", ""],
    ]
    ev = _document(rows, [[1, 3, 2, 1], [3, 3, 2, 1]]).pre_ingest()
    (fact,) = ev.search_facts("West Private 2024")
    assert fact["value"] == "9"
    assert [label["value"] for label in fact["row_labels"]] == ["Private", "West"]
    assert not ev.search_facts("North West 2024")


def test_overprinted_left_labels_follow_the_numeric_baseline() -> None:
    from realsoft_pdf.ruled_tables import _overlapping_label

    def word(value: str, y: float, x: float = 0) -> list[Ink]:
        return [Ink(x + 5 * i, x + 5 * i + 5, y, 10, char, "f", 1) for i, char in enumerate(value)]

    labels = word("Center", 17) + word("South", 20)
    edges = [0, 45, 80, 120, 160]
    assert _overlapping_label(labels + word("31", 20, 50), edges, 10) == ("Center", "South")
    assert _overlapping_label(labels + word("31", 17, 50), edges, 10) is None
    assert _overlapping_label(labels, edges, 10) is None
    assert _overlapping_label(word("South", 20) + word("Ltd", 17, 26) + word("31", 20, 50), edges, 10) is None


def test_bilingual_classification_and_merged_description_cover_the_whole_year_cycle() -> None:
    rows = [
        ["H.S Sections", "Import", "Re-Exports", "Years", "الأقسام"],
        ["Section 1", "56", "12", "2023", "القسم 1"],
        ["Grain", "57", "18", "2024", "الحبوب"],
        ["", "78", "20", "2025⁽¹⁾", ""],
        ["Section 2", "34", "19", "2023", "القسم 2"],
        ["Wood", "45", "23", "2024", "الأخشاب"],
        ["", "73", "16", "2025⁽¹⁾", ""],
    ]
    spans = [[r, c, 2, 1] for r in (2, 5) for c in (0, 4)]
    ev = _document(rows, spans).pre_ingest()
    facts = [f for f in ev.table_facts if f.get("numeric_value") and f["column"] == 1]
    assert [f["year"] for f in facts] == [2023, 2024, 2025] * 2
    assert [f["subject_en"] for f in facts] == ["Grain"] * 3 + ["Wood"] * 3
    assert [f["subject_ar"] for f in facts] == ["الحبوب"] * 3 + ["الأخشاب"] * 3
    assert [f["section_labels"][0]["row"] for f in facts] == [1] * 3 + [4] * 3
    assert [f["row_labels"][0]["row"] for f in facts] == [2] * 3 + [5] * 3
    assert not ev.search_facts("Grain Wood")
    rows[4][-1] = "القسم 3"
    assert not any(f.get("section_labels") for f in _document(rows, spans).pre_ingest().table_facts)


@pytest.mark.parametrize("wrong_side", [False, True])
def test_numbered_merged_labels_need_both_printed_axes(wrong_side: bool) -> None:
    from realsoft_pdf.tables import _PositionedWord, _split_numbered_labels

    rows = [["1. Airport\n2. Office", "8", "13", "1. مطار\n2. مكتب"], ["", "45", "12", ""]]
    spans = [[0, 0, 2, 1], [0, 3, 2, 1]]
    words = [_PositionedWord(x, y, str(i)) for x in (5, 155) for i, y in enumerate((5, 15), 1)]
    if wrong_side:
        words.pop()
    _split_numbered_labels(rows, spans, {0: (0, 10), 1: (10, 20)}, words, [0, 60, 90, 120, 165])
    if wrong_side:
        assert len(spans) == 2 and rows[1][0] == rows[1][-1] == ""
    else:
        assert not spans and rows[1] == ["2. Office", "45", "12", "2. مكتب"]


def test_closed_permutation_warns_without_changing_printed_values() -> None:
    from copy import deepcopy

    from realsoft_pdf.pre_ingestion import PreIngestionDocument

    facts = []
    for page, names in enumerate([["North", "West", "East"], ["West", "East", "North"]], 1):
        for i, name in enumerate(names, 1):
            for j in range(3):
                facts.append({
                    "id": f"{page}.{i}.{j}", "table_id": str(page), "row": i, "year": 2023 + j,
                    "numeric_value": str(i * 30 + j), "subject_en": f"{i}. {name}",
                    "unit_kind": "currency", "currency": "OMR", "scale": 1000, "source_page": page,
                })
    doc = PreIngestionDocument({}, ParseResult([]))
    doc.table_facts.extend(deepcopy(facts))
    (finding,) = doc.label_conflicts()
    assert finding["pages"] == [1, 2] and finding["years"] == [2023, 2024, 2025]
    assert finding["cycle"][0]["left"] == ["1.1.0", "1.1.1", "1.1.2"]
    assert finding["cycle"][0]["right_label"] == "1. West"
    assert doc.table_facts == facts
    doc.table_facts[-1]["scale"] = 1
    assert not doc.label_conflicts()
    doc.table_facts[:] = facts + [{**f, "row": 4} for f in facts[:3]]
    assert not doc.label_conflicts()


def test_shaded_numeric_rows_require_an_unambiguous_year_axis() -> None:
    from realsoft_pdf.ruled_tables import _annual_rows

    rows = [["5", "2021"], ["6", "2022"], ["4", "*2023"]]
    assert _annual_rows([["Total"], ["السنة"]], rows)
    assert not _annual_rows([["Total"], ["Amount"]], rows)
    assert not _annual_rows([["Total"], ["Year"]], [*rows, rows[-1]])


def test_inline_total_needs_exact_reconciliation_in_all_periods() -> None:
    data = [
        ["2021/ 2022", "2020/ 2021", "البيان"],
        ["18", "16", "طلبة\nالمجموع"], ["10", "7", "ذكور"], ["8", "9", "إناث"],
        ["13", "11", "مدرسون\nالمجموع"], ["7", "6", "ذكور"], ["6", "5", "إناث"],
    ]
    ev = _document(data).pre_ingest()
    facts = [f for f in ev.table_facts if "numeric_value" in f]
    assert [f["section_labels"][0]["value"] for f in facts] == ["طلبة"] * 6 + ["مدرسون"] * 6
    assert all(f["section_labels"][0]["source_line"] == 0 for f in facts)
    data[-1][1] = "8"
    assert not any(f.get("section_labels") for f in _document(data).pre_ingest().table_facts)


def test_short_repeated_pairs_need_three_independent_sections() -> None:
    rows = [["2022", "2021", "Item"]]
    for label in ["Applicants", "Graduates", "Enrollment"]:
        rows.extend([["", "", label], ["12", "9", "Local"], ["8", "6", "Foreign"]])
    assert not any(f.get("section_labels") for f in _document(rows[:-3]).pre_ingest().table_facts)
    ev = _document(rows).pre_ingest()
    assert sum(bool(f.get("section_labels")) for f in ev.table_facts) == 12


def test_mirrored_codes_stay_outside_the_year_axis() -> None:
    from realsoft_pdf.ruled_tables import _coded_series, _fused_year

    old = _document([["Activity *2023", "2022", "2021", "2020", "Name"], ["Trade 35", "6", "7", "8", "تجارة"]])
    assert _fused_year(old.tables[0])
    rows = [
        ["A", "Industry", "2023", "2022", "2021", "2020", "الصناعة", "أ"],
        ["1-", "Trade", "10", "20", "30", "40", "تجارة", "-1"],
        ["1.1", "Retail", "4", "8", "12", "16", "تجزئة", "1.1"],
        ["1.2", "Wholesale", "6", "12", "18", "24", "جملة", "1.2"],
    ]
    edges = [Rule(x, 0, 80) for x in range(0, 401, 50)]
    borders = [Rule(y, 0, 400) for y in (0, 20, 80)]
    window = []
    for i, row in enumerate(rows):
        y = 14 + i * 20
        ink = [Ink(50 * j + 10, 50 * j + 40, y, 9, value, "f", 1) for j, value in enumerate(row)]
        window.append((y, ink, row))
    candidate = _coded_series(window, edges, borders, 9, pymupdf.Matrix(1, 1))
    assert candidate and candidate.cells == rows
    table = Table(1, "t", None, "", rows, 1, candidate.paths, "t.csv", value_boxes=candidate.value_boxes)
    ev = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    facts = [f for f in ev.table_facts if "numeric_value" in f]
    assert len(facts) == 12
    assert all(2 <= f["column"] <= 5 for f in facts)
    assert any(f.get("subject_en") == "Retail" and f.get("year") == 2023 and f["value"] == "4" for f in facts)
    rows[2][-1] = "2.1"
    assert _coded_series(window, edges, borders, 9, pymupdf.Matrix(1, 1)) is None


