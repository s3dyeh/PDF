from realsoft_pdf import Block, Page, ParseResult, Table
from realsoft_pdf.tests.test_semantic_facts import trade


def test_bilingual_retrieval_keeps_cells_bound_to_their_period() -> None:
    doc = trade()
    q = "كم بلغت الصادرات السلعية في ٢٠٢٤ بمليون ريال عماني؟"
    (row,) = doc.search(q)
    (fact,) = doc.search_facts(q)
    assert fact["passage_id"] == row["id"]
    assert fact["embedding_text"] == "الصادرات السلعية في عام 2024: 25,054 مليون ريال عماني (بيانات مبدئية)."
    assert "Merchandise Exports in 2024: 25,054 million OMR (provisional)" in fact["embedding_text_en"]
    assert doc.search_facts("merchandise 2024 exports OMR provisional") == [fact]
    assert doc.search_facts("الصادرات السلعية ٢٥٬٠٥٤") == [fact]
    assert doc.search_facts("الصادرات السلعية 25054000000") == [fact]
    assert "25,054 مليون ريال عماني" in row["embedding_text"]
    assert "25,054 مليون ريال عماني" not in row["text"]
    assert row["embedding_text"] == next(c["embedding_text"] for c in doc.chunks if c["id"] == fact["parent_id"])
    for wrong in ("الصادرات السلعية 2023 25054", "صادرات 2027", "Merchandise exports 2023 provisional"):
        assert not doc.search_facts(wrong)
        assert not doc.search(wrong)
    row["requires_review"] = True
    assert not doc.search_facts(q) and not doc.search(q)


def test_caption_and_section_context_are_searchable_without_inventing_a_translation() -> None:
    table = Table(1, "data", None, "", [["المحافظة", "2024"], ["مسقط", "143,557"]], 1, [], "t.csv")
    caption = Block(1, "cap", None, "رخص قيادة المركبات حسب المحافظات", role="caption")
    doc = ParseResult([Page(0, "", "extracted", [caption, table], outline=("النقل",))]).pre_ingest()
    (fact,) = doc.search_facts("رخص قيادة المركبات مسقط 2024")
    assert "embedding_text_en" not in fact
    assert doc.search_facts("النقل ٢٠٢٤ مسقط") == [fact]
    assert fact["value"] == "143,557"


def test_partial_table_cannot_leak_excluded_cells_into_embeddings() -> None:
    cells = [["Item", "2024", "2023"], ["East", "5101", "30"], ["West", "7302", "40"], ["Total", "9999", "70"]]
    table = Table(1, "data", None, "", cells, 1, [], "t.csv")
    doc = ParseResult([Page(0, "", "extracted", [table])]).pre_ingest()
    assert doc.search_facts("2023 East")[0]["value"] == "30"
    for secret in ("2024", "5101", "7302", "9999"):
        assert not doc.search(secret) and not doc.search_facts(secret)
        for item in [*doc.passages, *doc.chunks, *doc.table_facts]:
            assert secret not in item.get("embedding_text", "")


def test_exact_phrase_precedes_scattered_terms_and_original_offsets_survive() -> None:
    doc = ParseResult([Page(0, "Sales and revenue.\n\nSales revenue.", "extracted")]).pre_ingest()
    exact, loose = doc.search("sales revenue")
    assert exact["text"] == "Sales revenue." and exact["start"] > loose["start"]
    assert not doc.search("") and not doc.search_facts("ـ")
