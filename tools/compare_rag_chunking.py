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
from tools.check_trade_questions import rank


def evaluate(text: str, cases: list, settings: RagChunking, trials: int) -> dict:
    chunks = text.split("\n" + SEPARATOR + "\n")
    count, limit = settings.counter()
    sizes = [count(c.strip()) for c in chunks]
    if any(not c.strip() for c in chunks) or max(sizes) > limit:
        raise ValueError("Empty or over-budget Markdown chunk")
    # Use the exact same treatment as check_trade_questions --plain-text.
    # The evidence targets are only checked after ranking the passages.
    plain = ["\n".join(line.removeprefix("### ") for line in c.split("\n")) for c in chunks]
    results = []
    for number, (question, ranks, order) in enumerate(rank(plain, cases), 1):
        results.append(
            {
                "line": number,
                "question": question,
                "ranks": ranks,
                "top": [i + 1 for i in order[:3]],
                "matched": all(r and r <= 3 for r in ranks) if ranks else None,
            }
        )
    scores = []
    for seed in range(trials):
        shuffled = plain.copy()
        random.Random(seed).shuffle(shuffled)
        scores.append(sum(1 for _, rs, _ in rank(shuffled, cases) if rs and all(r and r <= 3 for r in rs)))
    return {
        "chunks": len(chunks),
        "model_limit": limit,
        "median_tokens": median(sizes),
        "max_tokens": max(sizes),
        "total_tokens": sum(sizes),
        "scored": sum(r["matched"] is not None for r in results),
        "top1": sum(1 for r in results if r["ranks"] and all(v == 1 for v in r["ranks"])),
        "top3": sum(r["matched"] is True for r in results),
        "shuffled_top3": scores,
        "shuffled_mean": mean(scores) if scores else None,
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
    args = parser.parse_args()
    if args.shuffles < 0:
        parser.error("--shuffles cannot be negative")
    data = json.loads(args.evidence.read_bytes())
    cases = json.loads(args.cases.read_bytes())
    settings = RagChunking(args.tokenizer, args.max_tokens)
    report = {
        "evidence": hashlib.sha256(args.evidence.read_bytes()).hexdigest(),
        "cases": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "tokenizer": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "heading_boost": False,
        "variants": {},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, merge, context in (
        ("baseline", False, False),
        ("merge", True, False),
        ("context", False, True),
        ("dynamic", True, True),
    ):
        policy = replace(settings, merge=merge, parallel_context=context)
        text = rag_markdown(data, chunking=policy, detailed=False)
        result = evaluate(text, cases, policy, args.shuffles)
        report["variants"][name] = result
        with (args.out / f"{name}.md").open("xb") as stream:
            stream.write(text.encode())
        print(name, result["chunks"], "chunks, top 3", result["top3"], "/", result["scored"], flush=True)
    with (args.out / "comparison.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
