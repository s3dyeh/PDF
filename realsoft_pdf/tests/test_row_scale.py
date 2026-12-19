import pytest

from realsoft_pdf import Block, Page, ParseResult, PreIngestionDocument, Table
from realsoft_pdf.evidence_search import FactSearch


def _sample(unit: str, subject: str) -> PreIngestionDocument:
    cells = [["Item", "2024", "2023"], [subject, "73", "70"]]
    blocks = [
        Block(1, "unit", None, unit, role="unit"),
        Table(1, "volumes", None, "", cells, 1, [], "volumes.csv"),
    ]
    return ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest()


@pytest.mark.parametrize(
    ("unit", "subject", "kind", "scale"),
    [
        ("عدد\nNo.", "Post boxes (000)", "count", 1000),
        ("عدد\nNo.", "Post offices", "count", 1),
        ("", "Land (000 Feddan)", "feddan", 1000),
        ("", "المحاصيل ( 000 طن )", "ton", 1000),
        ("", "Oil (000 BBL)", "barrel", 1000),
        ("ملیون قدم مكعب\nMNSCF", "Gas", "scf", 1000000),
    ],
)
def test_row_scale_and_context_survive_export(unit: str, subject: str, kind: str, scale: int) -> None:
    doc = _sample(unit, subject)
    cell = next(f for f in doc.retrieval_dict()["table_facts"] if f.get("year") == 2024)
    assert cell["unit_kind"] == kind and cell["scale"] == scale
    assert cell["value"] == "73" and cell["normalized_value"] == str(73 * scale)


@pytest.mark.parametrize(
    ("unit", "subject"),
    [("percent", "Visitors (000)"), ("million USD", "Visitors (000)"), ("No.", "Rate (000)")],
)
def test_dont_multiply_rates_or_conflicting_scales(unit: str, subject: str) -> None:
    fact = next(f for f in _sample(unit, subject).table_facts if f.get("year") == 2024)
    assert "normalized_value" not in fact


def test_postings_preserve_filtering_ranking_and_order() -> None:
    doc = _sample("No.", "Post boxes (000)")
    search = FactSearch(doc)
    for query in ("", "Post", "boxes 2023 73", "73000", "unknown", "عام 2024", "Post boxes 2024"):
        assert search(query) == doc.search_facts(query)
    assert not search("boxes 2023 73")
    assert len(search("Post boxes 2024")) == 1


@pytest.mark.parametrize(
    ("ar", "en", "normalized"),
    [("الأشجار (000)", "Trees (000)", "73000"), ("الوزن (طن)", "Weight (kg)", None)],
)
def test_nearest_bilingual_section_must_agree(ar: str, en: str, normalized: str | None) -> None:
    from realsoft_pdf.semantic_facts import _measurement

    fact = {
        "value": "73", "numeric_value": "73", "column_path": ["2024"],
        "section_labels": [
            {"row": 1, "column": 0, "value": "Land (Feddan)"},
            {"row": 1, "column": 3, "value": "الأرض (فدان)"},
            {"row": 2, "column": 0, "value": en},
            {"row": 2, "column": 3, "value": ar},
        ],
    }
    _measurement(fact, ["Olives"], {})
    assert fact.get("normalized_value") == normalized
    _measurement(fact, ["Olives (kg)"], {})
    assert fact["unit_kind"] == "kg" and fact["scale"] == 1
