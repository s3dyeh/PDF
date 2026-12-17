from itertools import combinations

import pytest

from realsoft_pdf import Block, Page, ParseResult, Table
from realsoft_pdf.partition import optimal_ranges
from realsoft_pdf.rag_markdown import SEPARATOR


def test_certify_minimum_path_and_nonoverlap() -> None:
    sizes = [5, 3, 1, 5, 2, 14, 2, 4, 3]
    affinity = [1, 4, 0, 0, 0, 0, 6, 1]
    cap = 10

    def cost(cuts: tuple[int, ...]) -> int:
        points = (0, *cuts, len(sizes))
        penalty = sum(affinity[i - 1] * cap**2 for i in cuts)
        for a, b in zip(points, points[1:]):
            size = sum(sizes[a:b])
            if size > cap and b > a + 1:
                return 10**9
            penalty += cap**2 + max(0, cap - size) ** 2
        return penalty

    ranges = optimal_ranges(sizes, cap, affinity)
    assert [i for a, b in ranges for i in range(a, b)] == list(range(len(sizes)))
    assert (5, 6) in ranges
    assert cost(tuple(a for a, b in ranges[1:])) == min(
        cost(cuts) for n in range(len(sizes)) for cuts in combinations(range(1, len(sizes)), n)
    )
    assert optimal_ranges([2] * 5, 8) == [(0, 2), (2, 5)]
    assert optimal_ranges([2] * 5, 8, [0, 5, 5, 0]) == [(0, 1), (1, 5)]
    assert optimal_ranges([], 12) == []
    with pytest.raises(ValueError):
        optimal_ranges([2, 3], 12, [1, 0])


def test_source_markers_cannot_split_the_document() -> None:
    text = f"First {SEPARATOR} second. The value was 25,054 million OMR. Final phrase."
    result = ParseResult([Page(0, text, "extracted")]).pre_ingest(max_chunk_tokens=16)
    md = result.rag_markdown(title="Measurements")
    chunks = md.split("\n\n" + SEPARATOR + "\n\n")
    assert len(chunks) > 2 and md.count(SEPARATOR) == len(chunks) - 1
    assert "Measurements" not in md
    assert all(c.startswith("# PDF 1") for c in chunks[1:])
    assert all(md.count(word) == 1 for word in ("First", "second", "25,054 million OMR", "Final"))
    assert "25,054 million OMR" in md
    assert md == result.rag_markdown(title="Measurements")


def test_checked_operands_and_source_links() -> None:
    rows = [["Group", "% Female", "Total", "Female", "Male"], ["Azure", "33.3", "3", "1", "2"]]
    doc = ParseResult(
        [
            Page(
                0,
                "",
                "extracted",
                [
                    Block(1, "paragraph", None, "Azure was recorded."),
                    Table(1, "grid", None, "", rows, 1, [], "grid.csv"),
                ],
            )
        ]
    )
    md = doc.render("rag_md")
    chunks = md.split(SEPARATOR)
    (ratio,) = [chunk for chunk in chunks if "Ratio operands" in chunk]
    assert all(s in ratio for s in ("33.3", "Numerator", "Denominator", "PDF 1"))
    assert any("Text and table label match · Azure" in c and "Mentioned in text" in c for c in chunks)
    assert any("Components of total" in c and "Female = 1" in c and "Male = 2" in c for c in chunks)
    assert all("PDF 1" in c for c in chunks[1:])


def test_term_filters_and_dynamic_comparisons_without_dates() -> None:
    rows = [["Texture", "Firing", "Light"], ["Coarse", "Dry", "23"], ["Smooth", "Dry", "19"], ["Smooth", "Wet", "22"]]
    doc = ParseResult([Page(0, "", "extracted", [Table(1, "grid", None, "", rows, 1, [], "x.csv")])])
    chunks = doc.render("rag_md").split(SEPARATOR)
    (dry,) = [chunk for chunk in chunks if "Dry · Compare by Texture" in chunk]
    assert "Coarse = 23" in dry and "Smooth = 19" in dry and "22" not in dry
    assert all(not s.strip().startswith(SEPARATOR) for s in chunks)
