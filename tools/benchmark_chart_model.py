"""Full PDF pass, followed by an isolated chart specialist benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from realsoft_pdf import ParseResult, PreIngestionDocument, parse
from realsoft_pdf.deplot import PROMPT, DePlotReader, deplot_markup
from realsoft_pdf.gradio_ui import _gradio_config
from realsoft_pdf.statistical_checks import literal_number
from realsoft_pdf.vision import Task
from tools.check_yearbook import run
from tools.compare_yearbook_tiers import SHA256, save_json
from tools.score_chart_readings import counts, score


def extract(source: Path, out: Path) -> None:
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Wrong edition")
    config = _gradio_config(None)
    out.mkdir(parents=True, exist_ok=True)
    folder = out / "flash"
    folder.mkdir()
    start = time.perf_counter()

    def progress(n: int, total: int) -> None:
        if n % 10 == 0 or n == total:
            print(n, total, round(time.perf_counter() - start, 2), flush=True)

    doc = parse(source, config=config, tier="flash", on_progress=progress)
    seconds = time.perf_counter() - start
    if [p.page_idx for p in doc.pages] != list(range(386)) or doc.document_id != SHA256:
        raise ValueError("Missing physical pages")
    save_json(
        folder / "run.json",
        dict(
            source=SHA256,
            parse_seconds=round(seconds, 3),
            tier=doc.tier,
            config_sha256=hashlib.sha256(config.read_bytes()).hexdigest() if config else None,
            pages=[dict(page=p.page_idx + 1, status=p.status, **{"processing": p.processing}) for p in doc.pages],
        ),
    )
    (folder / "parsed.zip").write_bytes(doc.render("zip"))
    print("Full extraction", seconds, flush=True)


WEIGHTS = "ab90055611f42fee327d9ecf3c9cdac63e847bd19a0ac8ea86b0e8134fe0711b"
REVISION = "6e76d62430da16986be3426bae32301fb9115397"
TARGETS = [(149, 1), (175, 1), (193, 1), (193, 3), (194, 1), (205, 1), (205, 2), (276, 1)]


def locators() -> list[str]:
    return [f"page:{page}:figure:{idx}" for page, idx in TARGETS]


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def infer(doc: ParseResult, out: Path, font: Path | None) -> None:
    if doc.document_id != SHA256:
        raise ValueError("Unrelated input")
    model = out / "models/deplot"
    if digest(model / "model.safetensors") != WEIGHTS:
        raise ValueError("Unverified model weights")
    cache = out / "predictions"
    cache.mkdir(exist_ok=True)
    start = time.perf_counter()
    reader = DePlotReader(model, font=font)
    settings = dict(
        model="google/deplot",
        revision=REVISION,
        sha256=WEIGHTS,
        prompt=PROMPT,
        font_sha256=digest(reader.font),
        max_tokens=reader.max_tokens,
        max_seconds=reader.max_seconds,
    )
    save_json(cache / "model.json", {**settings, "load_seconds": round(time.perf_counter() - start, 3)})
    for key in locators():
        image = doc.read(key)
        if image.role != "chart" or not image.data:
            raise ValueError(f"Missing chart {key}")
        data = image.data
        image_hash = hashlib.sha256(data).hexdigest()
        path = cache / (image_hash + ".json")
        if path.exists() and json.loads(path.read_text("utf8"))["settings"] == settings:
            continue
        begin = time.perf_counter()
        text, complete = reader.generate(data)
        seconds = round(time.perf_counter() - begin, 3)
        save_json(
            path,
            dict(settings=settings, locator=key, image_sha256=image_hash, raw=text, complete=complete, seconds=seconds),
        )
        print(key, complete, seconds, text[:110], flush=True)


class SavedCrops:
    """Bind locally generated answers to the exact bytes of the fresh PDF pass."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.calls: list[dict] = []
        self.settings = json.loads((folder / "model.json").read_text("utf8"))
        self.settings.pop("load_seconds")

    def recognize(self, data: bytes, task: Task) -> str:
        h = hashlib.sha256(data).hexdigest()
        row = json.loads((self.folder / (h + ".json")).read_text("utf8"))
        if (
            task != "chart"
            or row["image_sha256"] != h
            or row["settings"] != self.settings
            or row["settings"]["sha256"] != WEIGHTS
            or row["settings"]["revision"] != REVISION
        ):
            raise ValueError("Chart or model fingerprint mismatch")
        self.calls.append(row)
        return deplot_markup(row["raw"], row["complete"])


def numeric_words(text: str) -> set[Decimal]:
    return {v for token in text.split() if (v := literal_number(token)) is not None and abs(v) >= 10}


def audit_pages(source: Path, doc: ParseResult, evidence: PreIngestionDocument) -> list[dict]:
    """Independent page-local numeric inventory, separate from the gold cell checks."""
    import pymupdf

    by_page = defaultdict(list)
    for p in evidence.passages:
        by_page[p["page"]].append(p)
    table_counts = Counter(t["page"] for t in evidence.tables if t["requires_review"])
    figure_counts = Counter(t["page"] for t in evidence.figures if t.get("requires_review"))
    fact_pages = {p["id"]: p["page"] for p in evidence.passages if not p.get("requires_review")}
    facts = Counter(fact_pages[f["passage_id"]] for f in evidence.table_facts)
    rows = []
    with pymupdf.open(source) as pdf:
        for page, physical in zip(doc.pages, pdf, strict=True):
            n = physical.number + 1
            if page.page_idx + 1 != n:
                raise ValueError("Page mismatch")
            words = physical.get_text("words")
            matrix, height = physical.rotation_matrix, physical.rect.height
            # Exclude header and footer bands. This inventory checks presence
            # only, even if the same number occurs at multiple coordinates.
            tokens = numeric_words(
                " ".join(
                    w[4]
                    for w in words
                    if 0.05 < ((pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) * matrix).y / height) < 0.95
                )
            )
            native = numeric_words(page.text)
            for t in page.tables:
                for row in t.cells:
                    native.update(numeric_words(" ".join(row)))
            passages = by_page[n]
            eligible = [p for p in passages if not p.get("requires_review")]
            released = numeric_words(" ".join(p["text"] for p in eligible))
            rows.append(
                dict(
                    page=n,
                    status=page.status,
                    route=page.processing.get("route"),
                    layout=page.processing.get("layout"),
                    reference_numbers=len(tokens),
                    present_numbers=len(tokens & native),
                    eligible_numbers=len(tokens & released),
                    unmatched_examples=list(map(str, sorted(tokens - native)[:8])),
                    tables=len(page.tables),
                    tables_under_review=table_counts[n],
                    figures_under_review=figure_counts[n],
                    facts=facts[n],
                    charts=sum(i.role == "chart" for i in page.images),
                    passages=len(passages),
                    eligible=len(eligible),
                    unresolved=n in evidence.quality_report["unresolved_pages"],
                )
            )
    return rows


def evaluate(source: Path, folder: Path, doc: ParseResult) -> dict:
    started = time.perf_counter()
    evidence = doc.pre_ingest()
    prep = round(time.perf_counter() - started, 3)
    folder.mkdir(exist_ok=True)
    # These files belong only to this test run. Avoid mutating the input archive.
    export = folder / "pre_ingestion.json"
    export.write_text(json.dumps(evidence.to_dict(), ensure_ascii=False, allow_nan=False), "utf8")
    with (folder / "retrieval_passages.jsonl").open("w", encoding="utf8") as stream:
        for passage in evidence.retrieval_passages():
            print(json.dumps(passage, ensure_ascii=False), file=stream)
    save_json(folder / "quality_report.json", evidence.quality_report)
    save_json(folder / "pages.json", audit_pages(source, doc, evidence))
    report = run(source, export)
    save_json(folder / "benchmark.json", report)
    q = report["questions"]
    vis = report["visuals"]
    withheld = [c for c in q["cases"] if c["expected"] in ("abstain", "ambiguous", None)]
    answered = [c for c in q["cases"] if c not in withheld]
    metrics = dict(
        prepare_seconds=prep,
        questions=[q["matched"], q["expected"]],
        answerable=[sum(c["passed"] for c in answered), len(answered)],
        caution=[sum(c["passed"] for c in withheld), len(withheld)],
        sources=q["sources_matched"],
        cells=[report["matched"], report["expected"]],
        anchors=[report["anchors_matched"], report["anchors_expected"]],
        charts=[vis["chart_anchors_matched"], vis["chart_anchors_expected"]],
        chart_count=vis["charts"],
        review_regions=report["review"]["regions"],
        review_pages=report["review"]["pages"],
        held=vis["charts_held"],
        hospital_values=vis["hospital_values_matched"],
        vision_reviews=evidence.quality_report.get("vision_reviews", {}),
        retrieval_rows=report["retrieval_rows_checked"],
        facts=len(evidence.table_facts),
        released_digest=digest(folder / "retrieval_passages.jsonl"),
        facts_digest=hashlib.sha256(json.dumps(evidence.table_facts, sort_keys=True).encode()).hexdigest(),
        failures=len(report["failures"]),
    )
    print(folder.name, metrics, str(report["failures"])[:300], flush=True)
    return metrics


def compare(source: Path, out: Path, doc: ParseResult) -> None:
    if (
        digest(source) != SHA256
        or doc.document_id != SHA256
        or doc.tier != "flash"
        or [p.page_idx for p in doc.pages] != list(range(386))
    ):
        raise ValueError("Expected all 386 fresh physical pages")
    cases = json.loads(Path(__file__).with_name("yearbook_chart_cases.json").read_text("utf8"))
    if set(cases) != set(locators()):
        raise ValueError("Unexpected chart references")
    before = evaluate(source, out / "flash", doc)
    evidence = doc.pre_ingest(extract_table_facts=False, extract_sentences=False, build_index=False)
    reader = SavedCrops(out / "predictions")
    reviews = evidence.vision_candidates(reader, locators=locators(), limit=len(TARGETS))
    errors = {r["locator"]: r["status"] for r in reviews if r["status"] in {"error", "missing_preview"}}
    if errors:
        raise ValueError(f"Check the model and crop hashes, then rerun --infer-archive for {errors}")
    results = []
    for key, review, call in zip(locators(), reviews, reader.calls, strict=True):
        if key != call["locator"] or review["image_sha256"] != call["image_sha256"]:
            raise ValueError("Incorrect chart association")
        review["reader"] = "google/deplot"
        if review["status"] == "incomplete":
            review["reason"] = "invalid_table" if call["complete"] else "truncated"
        chart = doc.read(key).chart_data
        results.append(
            dict(
                locator=key,
                status=review["status"],
                reason=review.get("reason"),
                image_sha256=call["image_sha256"],
                complete=call["complete"],
                seconds=call["seconds"],
                **score(cases[key], chart, review.get("cells", [])),
            )
        )
    del evidence
    variant = replace(doc, vision_reviews=tuple(reviews))
    after = evaluate(source, out / "deplot", variant)
    save_json(out / "deplot/vision_reviews.json", reviews)
    pages = json.loads((out / "flash/pages.json").read_text("utf8"))
    quality = json.loads((out / "flash/quality_report.json").read_text("utf8"))
    settings = json.loads((out / "predictions/model.json").read_text("utf8"))
    summary = dict(
        sha256=SHA256,
        model=settings,
        flash=before,
        flash_plus_deplot=after,
        flash_seconds=json.loads((out / "flash/run.json").read_text("utf8"))["parse_seconds"],
        generation_seconds=round(sum(r["seconds"] for r in results), 3),
        pages=len(pages),
        unresolved=quality["unresolved_pages"],
        tables=quality["tables"],
        page_routes=quality["page_routes"],
        layout_pages=sum(bool(p["layout"]) for p in pages),
        numeric_inventory=[sum(p["present_numbers"] for p in pages), sum(p["reference_numbers"] for p in pages)],
        held_figure_ids=quality["review_figure_ids"],
        review_outcomes=Counter(r["status"] for r in reviews),
        review_reasons=Counter(r.get("reason", "candidate") for r in reviews),
        point_scores=counts(results),
        cases=results,
        identical_retrieval=before["released_digest"] == after["released_digest"],
        identical_facts=before["facts_digest"] == after["facts_digest"],
        identical_page_inventory=digest(out / "flash/pages.json") == digest(out / "deplot/pages.json"),
    )
    save_json(out / "comparison.json", summary)
    if (
        before["failures"]
        or after["failures"]
        or after["vision_reviews"] != summary["review_outcomes"]
        or not all(summary[k] for k in ("identical_retrieval", "identical_facts", "identical_page_inventory"))
    ):
        raise SystemExit("Full benchmark reported discrepancies. See comparison.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract-only", action="store_true")
    mode.add_argument("--infer-archive", type=Path)
    mode.add_argument("--compare-only", action="store_true")
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if args.infer_archive:
        infer(ParseResult.from_zip(args.infer_archive.read_bytes()), args.out, args.font)
        return
    if not args.compare_only:
        extract(args.pdf, args.out)
    if not args.extract_only:
        doc = ParseResult.from_zip((args.out / "flash/parsed.zip").read_bytes())
        if not args.compare_only:
            infer(doc, args.out, args.font)
        compare(args.pdf, args.out, doc)


if __name__ == "__main__":
    main()
