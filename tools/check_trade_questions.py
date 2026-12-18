"""Local evidence-recall check for the Oman foreign trade example. No model or network."""

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterator
from math import log
from pathlib import Path

STOP = set(
    "the a an and that to of in for on is were was which does what with came from went through are its how ما من في علي حسب لعام عن الي او جدول table".split()
)


def terms(s: str) -> set[str]:
    s = re.sub(r"(?<!\w)(?:[A-Z]\.)+[A-Z]\.?(?!\w)", lambda m: m[0].replace(".", ""), s)
    initials = [
        "".join(w[0] for w in p.split()).lower() for p in re.findall(r"\b[A-Z][a-z]+(?: +[A-Z][a-z]+){2,}\b", s)
    ]
    s = re.sub("[ً-ْـ]", "", s.lower()).translate(str.maketrans("أإآى", "اااي"))
    return {re.sub("^(?:وال|ال)", "", w) for w in re.findall(r"[a-z]+|[ء-ي]+|\d+", s) if len(w) > 1} | set(initials)


def scores(chunks: list[str], questions: list) -> Iterator[list[float]]:
    """Weight heading matches, especially numeric identifiers. Score before inspecting gold evidence."""
    tokens = [terms(c) for c in chunks]
    headings = [terms(" ".join(x for x in c.splitlines() if x.startswith("###"))) for c in chunks]
    df = Counter(w for ws in tokens for w in ws)
    idf = {w: log((len(chunks) + 1) / (n + 1)) for w, n in df.items()}
    for q, targets in questions:
        words = terms(q) - STOP

        def key(i: int) -> float:
            total = 0.0
            for w in sorted(words & tokens[i]):
                boost = 3.0 if w.isdigit() else 1.5
                total += (min(idf[w], 3) + 2) * (boost if w in headings[i] else 1)
            return total

        yield [key(i) for i in range(len(chunks))]


def rank(chunks: list[str], questions: list) -> Iterator[tuple[str, list[int | None], list[int]]]:
    for (q, targets), values in zip(questions, scores(chunks, questions)):
        order = sorted(range(len(chunks)), key=values.__getitem__, reverse=True)
        ranks = [
            next((j + 1 for j, i in enumerate(order) if all(k.lower() in chunks[i].lower() for k in keys)), None)
            for keys in targets
        ]
        yield q, ranks, order


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("markdown", type=Path)
    parser.add_argument("--separator", default="%%%%%%%%%%%%%%")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--plain-text", action="store_true", help="Keep heading text with normal body weight")
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).with_name("trade_questions.json"),
        help="Question and evidence pairs. Empty evidence requires manual review.",
    )
    args = parser.parse_args()
    if args.top_k < 1 or not args.separator.strip():
        parser.error("Provide a positive top-k and a nonempty separator")
    chunks = args.markdown.read_text("utf8").split("\n" + args.separator.strip() + "\n")
    if args.plain_text:
        chunks = [re.sub(r"^### ", "", chunk, flags=re.M) for chunk in chunks]
    if len(chunks) <= args.top_k or any(not c.strip() for c in chunks):
        parser.error("Check the separator. This benchmark needs more nonempty chunks than the requested top-k.")
    questions = json.loads(args.cases.read_text("utf8"))
    if not questions or any(
        not q.strip()
        or not isinstance(groups, list)
        or any(not g or not all(isinstance(s, str) and s.strip() for s in g) for g in groups)
        for q, groups in questions
    ):
        parser.error("Expected question strings paired with lists of nonempty evidence groups")
    cases = []
    for question, ranks, order in rank(chunks, questions):
        cases.append(
            dict(
                question=question,
                evidence_ranks=ranks,
                top_chunks=[i + 1 for i in order[: args.top_k]],
                covered=all(r is not None and r <= args.top_k for r in ranks) if ranks else None,
            )
        )
    matched = sum(case["covered"] is True for case in cases)
    expected = sum(case["covered"] is not None for case in cases)
    report = dict(
        chunks=len(chunks),
        top_k=args.top_k,
        plain_text=args.plain_text,
        matched=matched,
        expected=expected,
        manual_review=len(cases) - expected,
        cases=cases,
    )
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Evidence coverage at {args.top_k}: {matched}/{expected}. Manual review: {len(cases) - expected}.")
    raise SystemExit(int(not expected or matched != expected))


if __name__ == "__main__":
    main()
