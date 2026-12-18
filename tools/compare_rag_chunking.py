"""Controlled offline comparison. Run as python -m tools.compare_rag_chunking."""

import argparse
import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

from realsoft_pdf import RagChunking, rag_markdown
from realsoft_pdf.rag_markdown import SEPARATOR
from tools.check_trade_questions import scores


def analyze_order(plain: list[str], cases: list, trials: int) -> tuple[list[dict], list[int]]:
    """Check all tie resolutions at rank three and replay seeded permutations."""
    if len(plain) < 3:
        raise ValueError("Need at least three chunks for Top 3")
    permutations = []
    for seed in range(trials):
        shuffled = list(range(len(plain)))
        random.Random(seed).shuffle(shuffled)
        position = [0] * len(plain)
        for i, chunk in enumerate(shuffled):
            position[chunk] = i
        permutations.append(position)
    counts = [0] * trials
    results = []
    lower = [s.lower() for s in plain]
    for number, ((question, groups), values) in enumerate(zip(cases, scores(plain, cases)), 1):
        order = sorted(range(len(plain)), key=values.__getitem__, reverse=True)
        cutoff = values[order[2]]
        above = {i for i in order if values[i] > cutoff}
        tied = [i for i in order if values[i] == cutoff]
        slots = 3 - len(above)
        ranks = []
        required = []
        for group in groups:
            keys = [key.lower() for key in group]
            hits = [j for j, i in enumerate(order) if all(key in lower[i] for key in keys)]
            ranks.append(hits[0] + 1 if hits else None)
            if not hits or hits[0] >= len(above):
                required.append({order[j] for j in hits if values[order[j]] == cutoff})
        # Every group needs one complete supporting passage. A permutation
        # can hide a group iff enough tied non-hits can fill all open slots.
        guaranteed = all(len(tied) - len(hits) < slots for hits in required)
        successes = 0
        if groups:
            for seed, position in enumerate(permutations):
                selected = sorted(tied, key=position.__getitem__)[:slots]
                if guaranteed or all(hits.intersection(selected) for hits in required):
                    counts[seed] += 1
                    successes += 1
        results.append(
            dict(
                line=number,
                question=question,
                ranks=ranks,
                top=[i + 1 for i in order[:3]],
                matched=all(r and r <= 3 for r in ranks) if ranks else None,
                guaranteed=guaranteed if groups else None,
                tied_at_cutoff=len(tied),
                open_slots=slots,
                supporting_in_tie=[len(hits) for hits in required],
                shuffle_hits=successes if groups and trials else None,
            )
        )
    return results, counts


def evaluate(text: str, cases: list, settings: RagChunking, trials: int) -> dict:
    chunks = text.split("\n" + SEPARATOR + "\n")
    count, limit = settings.counter()
    sizes = [count(c.strip()) for c in chunks]
    if any(not c.strip() for c in chunks) or max(sizes) > limit:
        raise ValueError("Empty or over-budget Markdown chunk")
    # Use the exact same treatment as check_trade_questions --plain-text.
    # The evidence targets are only checked after ranking the passages.
    plain = ["\n".join(line.removeprefix("### ") for line in c.split("\n")) for c in chunks]
    results, counts = analyze_order(plain, cases, trials)
    return {
        "chunks": len(chunks),
        "model_limit": limit,
        "median_tokens": median(sizes),
        "max_tokens": max(sizes),
        "total_tokens": sum(sizes),
        "scored": sum(r["matched"] is not None for r in results),
        "top1": sum(1 for r in results if r["ranks"] and all(v == 1 for v in r["ranks"])),
        "top3": sum(r["matched"] is True for r in results),
        "guaranteed_top3": sum(r["guaranteed"] is True for r in results),
        "shuffled_top3": counts,
        "shuffled_mean": mean(counts) if counts else None,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--shuffles", type=int, default=0)
    parser.add_argument("--previous", type=Path, help="Compare a frozen prior export to the current dynamic export")
    parser.add_argument(
        "--source", type=Path, help="Verify the source digest and cite its basename in reference panels"
    )
    args = parser.parse_args()
    if args.shuffles < 0:
        parser.error("--shuffles cannot be negative")
    data = json.loads(args.evidence.read_bytes())
    cases = json.loads(args.cases.read_bytes())
    settings = RagChunking(args.tokenizer, args.max_tokens)
    if args.source:
        with args.source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != data["document"]["id"]:
                parser.error("Source PDF and evidence digest differ")
    report = {
        "evidence": hashlib.sha256(args.evidence.read_bytes()).hexdigest(),
        "cases": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "tokenizer": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "heading_boost": False,
        "source": args.source.name if args.source else None,
        "variants": {},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    variants = (
        ("baseline", False, False),
        ("merge", True, False),
        ("context", False, True),
        ("dynamic", True, True),
    )
    if args.previous:
        report["variants"]["previous"] = evaluate(args.previous.read_text("utf8"), cases, settings, args.shuffles)
        variants = variants[-1:]
    for name, merge, context in variants:
        policy = replace(settings, merge=merge, parallel_context=context)
        if name == "dynamic" and args.source:
            plain = rag_markdown(data, chunking=policy, detailed=False)
            report["variants"]["without_source_name"] = evaluate(plain, cases, policy, args.shuffles)
        text = rag_markdown(data, chunking=policy, detailed=False, source_name=args.source.name if args.source else "")
        result = evaluate(text, cases, policy, args.shuffles)
        report["variants"][name] = result
        if name == "dynamic":
            with (args.out / "document.rag.md").open("xb") as stream:
                stream.write(text.encode())
    for name, result in report["variants"].items():
        print(
            name,
            result["chunks"],
            "chunks, top 3",
            result["top3"],
            "/",
            result["scored"],
            "guaranteed",
            result["guaranteed_top3"],
            "shuffled mean",
            result["shuffled_mean"],
        )
    with (args.out / "comparison.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
