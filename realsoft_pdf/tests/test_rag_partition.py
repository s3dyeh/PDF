"""Offline tokenizer tests. No model download or hosted inference."""

import json
import sys
from itertools import product
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from realsoft_pdf import Block, Page, ParseResult, RagChunking, Table, rag_markdown
from realsoft_pdf.__main__ import main
from realsoft_pdf.rag_partition import Fragment, _partition, _split, plan


@pytest.fixture
def tokenizer(tmp_path: Path) -> Path:
    model = Tokenizer(models.WordPiece({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "pre": 3, "##view": 4}))
    model.pre_tokenizer = pre_tokenizers.Whitespace()
    model.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    model.enable_padding(length=10)
    model.enable_truncation(max_length=6)
    path = tmp_path / "tokenizer.json"
    model.save(str(path))
    return path


def test_token_count_includes_special_tokens_and_respects_model_cap(tokenizer: Path) -> None:
    tokenizer.with_name("tokenizer_config.json").write_text('{"model_max_length": 40}', encoding="utf8")
    tokenizer.with_name("sentence_bert_config.json").write_text('{"max_seq_length": 25}', encoding="utf8")
    count, limit = RagChunking(tokenizer, max_tokens=80, prefix="index ").counter()
    assert limit == 25
    assert count("preview") == 5
    assert count("preview " * 20) == 43
    assert RagChunking(tokenizer, 12).counter()[1] == 12
    with pytest.raises(ValueError):
        RagChunking(tokenizer, 0)


def test_shortest_path_beats_first_fit_and_matches_exhaustive_partitions() -> None:
    a = Fragment("alpha", ("x",), "a", frozenset(["a"]), frozenset(["b"]))
    b = Fragment("beta", ("x",), "b", frozenset(["b"]))
    c = Fragment("gamma", ("x",), "b", frozenset(["b"]))
    assert _partition([a, b, c], "", len, 12) == ["alpha", "beta\n\ngamma"]
    parts = [a, b, c, Fragment("delta", ("y",), "b"), Fragment("z", ("y",), "b")]
    for budget in range(8, 29):
        chunks = _partition(parts, "", len, budget)
        edges = [a.affinity(b) for a, b in zip(parts, parts[1:])]

        def loss(cuts: tuple[bool, ...]) -> float:
            sizes = [len(parts[0].text)]
            cost = 0.0
            for cut, edge, part in zip(cuts, edges, parts[1:]):
                if cut:
                    cost += edge
                    sizes.append(len(part.text))
                else:
                    if not edge:
                        return float("inf")
                    cost += 1 - edge
                    sizes[-1] += 2 + len(part.text)
            return cost + sum((s / budget) ** 2 for s in sizes) if max(sizes) <= budget else float("inf")

        cuts = tuple(not any(a.text + "\n\n" + b.text in chunk for chunk in chunks) for a, b in zip(parts, parts[1:]))
        assert loss(cuts) == pytest.approx(min(loss(c) for c in product([True, False], repeat=len(edges))))


def test_shared_entities_and_hard_boundaries(tokenizer: Path) -> None:
    config = RagChunking(tokenizer, 60)
    parts = [
        Fragment("first", ("chapter",), entities=frozenset({"entity"})),
        Fragment("next", ("chapter",), entities=frozenset({"entity"})),
        Fragment("new topic", ("chapter",), entities=frozenset({"another"})),
        Fragment("other page", ("different",), entities=frozenset({"another"})),
        "review only",
    ]
    assert plan(parts, "# Document", str, config) == [
        "# Document\n\nfirst\n\nnext",
        "# Document\n\nnew topic",
        "# Document\n\nother page",
        "# Document\n\nreview only",
    ]
    disabled = RagChunking(tokenizer, 60, merge=False)
    assert len(plan(parts, "# Document", str, disabled)) == len(parts)


def test_missing_source_row_cuts_a_relation_even_when_entities_match() -> None:
    a = Fragment("first", ("row",), entities=frozenset({"same"}), row=1)
    b = Fragment("third", ("row",), entities=frozenset({"same"}), row=3)
    assert _partition([a, b], "", len, 100) == ["first", "third"]


def test_oversize_uses_balanced_shortest_path_and_preserves_measurement_units() -> None:
    header = "### Items"
    items = ["- aa", "- bb", "- cc", "- dd"]
    # Three lines fit together. Two balanced pairs have a lower total cost.
    pieces = _split(header + "\n\n" + "\n".join(items), "", len, len(header) + 2 + 14)
    assert pieces == [header + "\n\n- aa\n- bb", header + "\n\n- cc\n- dd"]
    sentence = "alpha beta gamma 35 million USD delta epsilon and more"
    parts = _split("# PDF 9\n\n" + sentence, "", len, 26)
    assert " ".join(c.split("\n\n")[1] for c in parts) == sentence
    assert any("35 million USD" in c for c in parts)
    assert all(c.startswith("# PDF 9") and len(c) <= 26 for c in parts)


def test_oversize_prose_respects_sentence_boundaries() -> None:
    lines = ["A sample was measured.", "Another sample followed.", "وبعدها صدرت النتائج."]
    parts = _split("# PDF 2\n\n" + " ".join(lines), "", len, 45)
    assert parts == ["# PDF 2\n\n" + s for s in lines]


def _document() -> ParseResult:
    table = Table(
        1,
        "t",
        None,
        "",
        [
            ["Place", "Wells", "Years", "الموقع"],
            ["North", "341", "2010", "شمال"],
            ["North", "352", "2011", "شمال"],
            ["South", "453", "2010", "جنوب"],
            ["South", "476", "2011", "جنوب"],
        ],
        1,
        [],
        "sample.csv",
    )
    return ParseResult([Page(0, "", "extracted", [Block(1, "u", None, "kg", role="unit"), table])])


def test_real_temporal_links_merge_without_crossing_subjects_or_review(
    tokenizer: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = _document()
    config = RagChunking(tokenizer, 512)
    data = doc.pre_ingest().to_dict()
    snapshot = json.dumps(data, ensure_ascii=False)
    opts = dict(separator="@@", detailed=False)
    result = rag_markdown(data, chunking=config, **opts)
    assert result == doc.render("rag_md", chunking=config, **opts)
    assert snapshot == json.dumps(data, ensure_ascii=False)
    parts = result.split("\n@@\n")
    north = [p for p in parts if "### Place = North" in p]
    assert len(north) == 1 and north[0].count("### Place = North") == 2
    assert "2010" in north[0] and "2011" in north[0] and "### Place = South" not in north[0]
    assert len(parts) < len(rag_markdown(data, **opts).split("\n@@\n"))
    monkeypatch.setenv("REALSOFT_PDF_RAG_TOKENIZER", str(tokenizer))
    monkeypatch.setenv("REALSOFT_PDF_RAG_MAX_TOKENS", "512")
    assert doc.pre_ingest().rag_markdown(**opts) == result
    next(p for p in data["passages"] if p.get("row") == 1)["requires_review"] = True
    assert "341" not in rag_markdown(data, **opts)


def test_oversize_grid_repeats_header_and_retains_every_cell(tokenizer: Path) -> None:
    config = RagChunking(tokenizer, 34)
    count, limit = config.counter()
    head = "### Station\n\nPDF 1\n\nSeason | Value\n--- | ---"
    rows = [f"year{i} | {i + 300}" for i in range(12)]
    chunks = plan([head + "\n" + "\n".join(rows)], "# Doc", str, config)
    assert len(chunks) > 1
    assert all(head in c and count(c) <= limit for c in chunks)
    assert [s for c in chunks for s in c.splitlines() if s.startswith("year")] == rows
    with pytest.raises(ValueError, match="budget"):
        plan([head + "\n" + rows[0]], "# Doc", str, RagChunking(tokenizer, 3))


def test_cli_uses_local_tokenizer(tokenizer: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = _document()
    folder = tmp_path / "saved"
    doc.save(folder)
    target = tmp_path / "result.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "realsoft-pdf",
            "convert",
            str(folder),
            str(target),
            "--format",
            "rag_md",
            "--compact",
            "--rag-tokenizer",
            str(tokenizer),
            "--rag-max-tokens",
            "512",
        ],
    )
    main()
    assert target.read_text("utf8") == doc.render("rag_md", detailed=False, chunking=RagChunking(tokenizer, 512))


def test_bilingual_context_only_uses_released_text(tokenizer: Path) -> None:
    records = [
        ("text", "يتناول الفصل طرق قياس درجة الحرارة في المحطات"),
        ("paragraph_title", "الأدوات"),
        ("text", "- حساس\n- مقياس"),
        ("paragraph_title", "Introduction"),
        ("text", "This chapter describes temperature measurement at weather stations."),
        ("paragraph_title", "Instruments"),
        ("text", "- Sensor\n- Gauge"),
    ]
    blocks = [Block(1, str(i), None, s, role=role) for i, (role, s) in enumerate(records)]
    data = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest().to_dict()

    def instruments(context: bool = True) -> str:
        text = rag_markdown(
            data, chunking=RagChunking(tokenizer, 512, parallel_context=context), detailed=False, separator="@@"
        )
        return next(c for c in text.split("@@") if "Gauge" in c and "حساس" in c)

    assert "weather stations" in instruments()
    assert "weather stations" not in instruments(False)
    next(p for p in data["passages"] if "weather stations" in p["text"])["requires_review"] = True
    assert "weather stations" not in instruments()
