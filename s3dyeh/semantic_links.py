"""Literal mentions and proposed relations. Never promote text matches to verified identities."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

# Extraction tolerances and evidence requirements.
_MIN_LINK_PHRASE_PARTS = 2
_MIN_LINK_LABEL_CHARACTERS = 3
_MAX_LINK_PHRASE_WORDS = 6


_MAX_PREFIX_WORDS = 20

if TYPE_CHECKING:
    from .pre_ingestion import PreIngestionDocument

Record = dict[str, Any]


def semantic_links(doc: PreIngestionDocument, key: Callable[..., str]) -> Record:
    labels = defaultdict(set)
    for m in doc.analytics["dimension_members"]:
        for label in [m["label"], *m.get("aliases", [])]:
            if len(label) >= _MIN_LINK_LABEL_CHARACTERS and any(c.isalpha() for c in label):
                labels[label].add(m["id"])
    # Index exact names by their first token instead of scanning the whole lexicon per sentence.
    starts = defaultdict(list)
    for label in labels:
        if token := re.match(r"\w+", label):
            starts[token[0]].append(label)
    entities = {}
    mentions = []
    claims = []
    candidates = []
    eligible = {p["id"] for p in doc.retrieval_passages()}
    sentences = {s["id"]: s for s in doc.sentences if s["passage_id"] in eligible}

    def entity(label: str) -> str:
        uid = "term_" + key(doc.document["id"], label)
        if uid not in entities:
            entities[uid] = dict(id=uid, label=label, member_candidates=sorted(labels.get(label, ())))
        return uid

    for s in sentences.values():
        text = s["text"]
        # A colon followed by an explicit list is a relationship in the text,
        # not proof of a particular domain predicate. Preserve the exact clause.
        prefix, sep, tail = text.rpartition(":")
        if sep and re.search(r"[,،;؛]", tail):
            head, _, predicate = prefix.rpartition(":")
            parts = re.split(r"[,،;؛]|\s+and\s+", tail.strip().rstrip(".。"), flags=re.I)
            if (
                _MIN_LINK_PHRASE_PARTS <= len(parts)
                and len(prefix.split()) <= _MAX_PREFIX_WORDS
                and all(0 < len(p.split()) <= _MAX_LINK_PHRASE_WORDS and any(ch.isalpha() for ch in p) for p in parts)
            ):
                label = head.strip() or predicate.strip()
                if label and predicate.strip():
                    cid = "list_" + key(s["id"], prefix)
                    claims.append(dict(id=cid, sentence_ids=[s["id"]], qualifiers={}, clause=predicate.strip()))
                    for part in dict.fromkeys(p.strip() for p in parts):
                        candidates.append(
                            dict(
                                source=entity(label),
                                target=entity(part),
                                type="lists",
                                claim_id=cid,
                                status="candidate",
                                method="explicit_list",
                            )
                        )
        for match in re.finditer(r"\w+", text):
            for name in starts.get(match[0], ()):
                end = match.start() + len(name)
                if text.startswith(name, match.start()) and (end == len(text) or not text[end].isalnum()):
                    mentions.append(dict(entity_id=entity(name), sentence_id=s["id"], start=match.start(), end=end))
    for t in doc.triples:
        if not all(sid in sentences for sid in t["sentence_ids"]):
            continue
        source = entity(t["subject"])
        target = entity(t["object"])
        claims.append(dict(id=t["id"], sentence_ids=t["sentence_ids"], qualifiers=t["qualifiers"]))
        candidates.append(
            dict(
                source=source,
                target=target,
                type=t["predicate"],
                claim_id=t["id"],
                status="candidate",
                method="literal_triple",
            )
        )
    # Shared names across datasets are alignment hints, never a join on their own.
    for label, ids in labels.items():
        if len(ids) > 1:
            entity(label)
    return dict(entities=list(entities.values()), mentions=mentions, claims=claims, candidate_edges=candidates)
