"""Evidence checks independent of the sample document and query set."""

import random
from itertools import permutations

from realsoft_pdf import Block, Page, ParseResult, Table, rag_markdown
from realsoft_pdf.rag_grids import _observed_equations
from realsoft_pdf.rag_markdown import _Markdown
from tools.check_trade_questions import rank
from tools.compare_rag_chunking import analyze_order


def test_order_bound_matches_every_permutation_and_seeded_ranking() -> None:
    chunks = ["water storage a1", "water a2", "water a3", "water a4", "water a5"]
    cases = [
        ("water storage", [["a1"], ["a2"]]),
        ("water storage", [["a1"], ["water"]]),
        ("water", [["absent"]]),
        ("water", [["water", "a3"]]),
        ("water", []),
    ]
    results, counts = analyze_order(chunks, cases, 20)

    def evaluate(order: list[str]) -> list[bool | None]:
        return [all(r is not None and r <= 3 for r in ranks) if ranks else None for _, ranks, _ in rank(order, cases)]

    all_orders = [evaluate(list(p)) for p in permutations(chunks)]
    assert [r["guaranteed"] for r in results] == [
        all(row[i] for row in all_orders) if targets else None for i, (_, targets) in enumerate(cases)
    ]
    for seed, count in enumerate(counts):
        shuffled = chunks.copy()
        random.Random(seed).shuffle(shuffled)
        assert count == evaluate(shuffled).count(True)
    for word in ("only", "absent"):
        # Two open slots, one possible distractor, no single privileged hit.
        rows, _ = analyze_order(
            ["top only", "top proof", "top proof", "top proof", "top"], [(f"top {word}", [["proof"]])], 0
        )
        assert rows[0]["guaranteed"]


def test_qualified_siblings_keep_original_labels_and_period() -> None:
    cells = [
        ["Item", "2014", "2015"],
        ["Dock (Cold)", "123", "157"],
        ["Dock (Dry)", "244", "251"],
        ["Field (Dry)", "231", "277"],
    ]
    table = Table(1, "t", None, "", cells, 1, [], "sample.csv")
    data = (
        ParseResult([Page(0, "", "extracted", [Block(1, "u", None, "kg", role="unit"), table])]).pre_ingest().to_dict()
    )
    parts = rag_markdown(data, detailed=False, separator="@@@").split("@@@")
    part = next(p for p in parts if "Separate items" in p and "2014" in p)
    assert "Dock (Cold) = 123" in part and "Dock (Dry) = 244" in part
    assert "Field" not in part and "251" not in part
    next(p for p in data["passages"] if p.get("row") == 2)["requires_review"] = True
    assert "Separate items" not in rag_markdown(data, detailed=False)


def test_numeric_identities_require_independent_complete_series() -> None:
    names = {s: s for s in ("Incoming", "Outgoing", "Volume", "Change")}
    periods = [(48, 10, 58, 38), (51, 12, 63, 39), (55, 17, 72, 38)]
    data = {
        i: {key: ({"numeric_value": str(value)}, None) for key, value in zip(names, row)}
        for i, row in enumerate(periods)
    }
    targets = ("Volume", "Change")
    assert not _observed_equations({0: data[0], 1: data[1]}, names, targets)
    assert _observed_equations(data, names, targets)
    data[1]["Volume"][0]["numeric_value"] = "117"
    assert not _observed_equations(data, names, targets)


def test_reference_citation_excludes_paths_and_respects_budget() -> None:
    data = ParseResult([Page(0, "Header", "extracted")]).pre_ingest().to_dict()
    md = _Markdown(data, r"C:\private\reports/sample.pdf")
    md.render("@@@", False, False)
    assert md.cite_document("Glossary") == "Glossary\n\nSource · sample.pdf"
    assert md.cite_document("word " * md.budget) == "word " * md.budget


def test_pivot_distinguishes_row_amount_and_grand_total() -> None:
    rows = [
        ["Class", "Total", "Soil", "Water", "Years", "البيان"],
        ["A", "330", "215", "115", "2014", "أ"],
        ["A", "350", "226", "124", "2015", "أ"],
        ["B", "336", "211", "125", "2014", "ب"],
        ["B", "339", "217", "122", "2015", "ب"],
        ["Grand Total", "666", "426", "240", "2014", "الجملة"],
        ["Grand Total", "689", "443", "246", "2015", "الجملة"],
    ]
    table = Table(1, "t", None, "", rows, 1, [], "sample.csv")
    data = (
        ParseResult([Page(0, "", "extracted", [Block(1, "u", None, "kg", role="unit"), table])]).pre_ingest().to_dict()
    )
    parts = rag_markdown(data, detailed=False, separator="@@@").split("@@@")
    assert any("Row subtotal | 330 | 350" in s and "Class = A" in s for s in parts)
    assert any("Grand Total" in s and "Total | 666 | 689" in s for s in parts)
    assert any("Row subtotal ↔ Total" in s for s in parts)
    assert data["tables"][0]["column_paths"][1] == ["Total"]
