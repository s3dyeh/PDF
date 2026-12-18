"""Matched fresh runs on all eleven figures held in the previous yearbook audit."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pymupdf

from realsoft_pdf import ParseResult
from realsoft_pdf.evidence_review import screen_suggestion
from tools.compare_yearbook_tiers import SHA256, TIERS, align, benchmark_version, extract, replay, save_json

PAGES = [149, 175, 193, 194, 205, 257, 258, 276, 324]
CONTEXT = sorted(PAGES + [150, 176, 183, 187, 188, 189, 202, 277])


def check_points(source: Path, matched: dict, tables: list[dict]) -> list[dict]:
    """Check every released value at independent physical positions and verify the linked row."""
    results = []
    with pymupdf.open(source) as pdf:
        for page, ys, start in [(257, [155, 355], 2015), (258, [203, 384], 2020), (324, [186], 19)]:
            obj = matched[f"page:{page}:figure:1"]
            t = next(t for t in tables if t["locator"] == f"page:{page}:table:0")
            words = pdf[page - 1].get_text("words")
            for j, y in enumerate(ys):
                row = 3 if page == 324 else (1, 9)[j]
                series = obj["chart_data"]["series"][j]
                xs = [214, 257, 299, 346, 393] if page == 324 else [209, 253, 297, 342, 386]
                for c, x in enumerate(xs, 1):
                    actual = [v for a, b, u, w, v, *_ in words if abs((a + u) / 2 - x) < 3 and abs((b + w) / 2 - y) < 3]
                    i = 5 - c
                    label = str(start + i) if page != 324 else f"{20 + i}/{19 + i}"
                    value = t["cells"][row][c]
                    passed = (
                        actual == [value]
                        and not obj.get("requires_review")
                        and not t["requires_review"]
                        and series.get("method") == "source_table"
                        and series["sources"][i] == {"locator": t["locator"], "row": row + 1}
                        and obj["visual_rows"][1 + i][0] == label
                        and obj["visual_rows"][1 + i][j + 1] == value
                    )
                    results.append(dict(page=page, category=label, row=row, column=c, value=value, matched=passed))
    return results


def compare(source: Path, baseline: Path, previous: Path, out: Path) -> None:
    version = benchmark_version()
    full = ParseResult.from_zip((baseline / "book.zip").read_bytes())
    # A saved reference may predate the current set of selectable tiers.
    reference = previous / TIERS[0]
    if not reference.is_dir():
        reference = previous / "flash"
    prior = ParseResult.from_zip((reference / "parsed.zip").read_bytes())
    if full.document_id != SHA256 or prior.document_id != SHA256 or len(full.pages) != 386:
        raise ValueError("Wrong reference archive")
    old = json.loads((reference / "reviewed.json").read_text("utf8"))
    cohort = [f for f in old["figures"] if f["role"] == "chart" and f.get("requires_review")]
    if len(cohort) != 11 or {f["page"] for f in cohort} != set(PAGES):
        raise ValueError("Expected eleven previous review charts")
    old_pages = json.loads((reference / "run.json").read_text("utf8"))["targets"]
    replacement = {p.page_idx: p for p in prior.pages if p.page_idx + 1 in old_pages}
    control = replace(full, pages=[replacement.get(p.page_idx, p) for p in full.pages])
    summary = {"sha256": SHA256, "target_pages": PAGES, "parsed_pages": CONTEXT, "benchmark": version, "tiers": {}}
    before = out / "control"
    before.mkdir(exist_ok=True)
    report = replay(source, control, control, set(), before, {})
    summary["previous_extraction"] = {
        "questions": [report["questions"]["matched"], report["questions"]["expected"]],
        "chart_anchors": [report["visuals"]["chart_anchors_matched"], report["visuals"]["chart_anchors_expected"]],
        "held": report["visuals"]["charts_held"],
        "failed_questions": [q["question"] for q in report["questions"]["cases"] if not q["passed"]],
    }
    settings = []
    pairs = {}
    for tier in TIERS:
        folder = out / tier
        log = json.loads((folder / "run.json").read_text("utf8"))
        trial = ParseResult.from_zip((folder / "parsed.zip").read_bytes())
        if (
            trial.tier != tier
            or trial.document_id != SHA256
            or log["targets"] != PAGES
            or [p.page_idx + 1 for p in trial.pages] != CONTEXT
        ):
            raise ValueError("Mismatched extraction")
        settings.append((log["config_sha256"], log["resources"]))
        evidence = trial.pre_ingest()
        save_json(folder / "reviewed.json", evidence.to_dict())
        matches = align(cohort, [f for f in evidence.figures if f["role"] == "chart"])
        if len(matches) != 11 or any(matches[f["locator"]]["id"] != f["id"] for f in cohort):
            raise ValueError("Missing or shifted chart identity")
        pairs[tier] = matches
        points = check_points(source, matches, evidence.tables)
        save_json(folder / "point_checks.json", points)
        held = [f for f in matches.values() if f["requires_review"]]
        if any(f.get("passage_id") in {p["id"] for p in evidence.retrieval_passages()} for f in held):
            raise ValueError("Held chart present in retrieval")
        with (folder / "retrieval_passages.jsonl").open("w", encoding="utf8") as stream:
            for p in evidence.retrieval_passages():
                print(json.dumps(p, ensure_ascii=False), file=stream)
        retries = [f["vision_review"] for f in held if "vision_review" in f]
        if len(retries) != (len(held) if tier == "advanced" else 0) or Counter(
            r["image_sha256"] for r in retries
        ) != Counter(c["image_sha256"] for c in log["vision_calls"] if c["task"] == "chart"):
            raise ValueError("Incomplete visual retry coverage")
        raw = replay(source, control, trial, set(CONTEXT), folder, {})
        questions = raw["questions"]
        subset = [q for q in questions["cases"] if any(h[1] in matches for g in q["evidence"] for h in g)]
        summary["tiers"][tier] = dict(
            seconds=log["parse_seconds"],
            layout_calls=len(log["layout_calls"]),
            vision_calls=len(log["vision_calls"]),
            vision_seconds=round(sum(c["seconds"] for c in log["vision_calls"]), 3),
            outcomes=Counter(r["status"] for r in retries),
            reasons=Counter(r.get("reason", "incomplete") for r in retries),
            released=[key for key, f in matches.items() if not f["requires_review"]],
            held=[f["locator"] for f in held],
            matched_points=sum(p["matched"] for p in points),
            questions=[questions["matched"], questions["expected"]],
            source_checks=questions["sources_matched"],
            chart_questions=[sum(q["passed"] for q in subset), len(subset)],
            chart_anchors=raw["visuals"]["chart_anchors_matched"],
            numeric_cells=raw["matched"],
            failures=raw["failures"],
            cases={key: f["verification"] for key, f in matches.items()},
        )
    if settings[0] != settings[1] or version != benchmark_version():
        raise ValueError("Inconsistent configuration or fixtures")
    summary["differences"] = [
        key
        for key, a in pairs[TIERS[0]].items()
        if any(
            a[k] != pairs["advanced"][key][k]
            for k in ("id", "visual_rows", "chart_data", "verification", "requires_review")
        )
    ]
    if (out / "vision.jsonl").exists():
        rows = [json.loads(s) for s in (out / "vision.jsonl").read_text("utf8").splitlines()]
        old_reviews = {
            r["locator"]: r
            for r in ParseResult.from_zip((previous / "advanced/parsed.zip").read_bytes()).vision_reviews
        }
        if Counter(r["locator"] for r in rows) != Counter(f["locator"] for f in cohort) or any(
            r["image_sha256"] != old_reviews[r["locator"]]["image_sha256"] for r in rows
        ):
            raise ValueError("Crops changed between model settings")
        for name, readings in [("previous_512", old_reviews), ("tiled_960", {r["locator"]: r for r in rows})]:
            screened = [screen_suggestion(f, readings[f["locator"]]) for f in cohort]
            save_json(out / f"{name}.json", screened)
            summary[name] = dict(
                status=Counter(r["status"] for r in screened),
                reasons=Counter(r.get("reason", r["status"]) for r in screened),
            )
    save_json(out / "comparison.json", summary)
    for tier, values in summary["tiers"].items():
        print(
            tier,
            {k: v for k, v in values.items() if k not in {"cases", "held", "failures"}},
            str(values["failures"])[:400],
        )
    if any(v["failures"] or v["matched_points"] != 25 for v in summary["tiers"].values()):
        raise SystemExit("Review failed checks in comparison.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract-only", action="store_true")
    mode.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    if not args.compare_only:
        for tier in TIERS:
            extract(args.pdf, args.baseline, args.out, args.config, tier, selection=(PAGES, CONTEXT))
    if not args.extract_only:
        compare(args.pdf, args.baseline, args.previous, args.out)


if __name__ == "__main__":
    main()
