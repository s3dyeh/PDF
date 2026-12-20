"""Independent evidence ranking reference used by the retrieval regression tests."""

import random
import re
from collections import Counter
from collections.abc import Iterator
from math import log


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
