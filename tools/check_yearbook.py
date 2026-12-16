"""Compare an evidence export to selected physical regions of the Oman 2025 PDF."""

import argparse
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path
from typing import Any

import pymupdf

# Physical page, table index on page, numeric rectangle in visible PDF points,
# half-open matrix column range and row count. These regions were inspected
# visually and are deliberately independent of the parser's inferred boxes.
REGIONS = [
    (293, 0, (194, 155, 391, 360), 1, 7, 14),
    (293, 1, (194, 389, 391, 507), 1, 7, 9),
    (155, 0, (174, 320, 438, 446), 1, 7, 13),
    (201, 0, (160, 245, 437, 435), 1, 5, 7),
    (39, 0, (191, 195, 629, 368), 1, 13, 4),
    (110, 0, (229, 185, 635, 480), 2, 8, 10),
    (117, 0, (80, 223, 728, 280), 0, 11, 3),
    (237, 0, (239, 160, 353, 655), 2, 5, 24),
    (51, 0, (57, 201, 447, 433), 0, 9, 9),
    (51, 1, (57, 584, 447, 786), 0, 3, 8),
    (57, 0, (80, 190, 676, 515), 0, 12, 18),
    (58, 0, (80, 169, 708, 516), 0, 12, 18),
    (81, 0, (117, 204, 478, 433), 1, 10, 12),
    (81, 1, (117, 553, 478, 782), 1, 10, 12),
    (94, 0, (151, 245, 444, 433), 1, 5, 9),
    (94, 1, (151, 575, 444, 785), 1, 5, 12),
    (212, 0, (200, 178, 395, 470), 1, 3, 11),
    (316, 0, (215, 211, 648, 539), 1, 3, 12),
    (177, 0, (250, 163, 512, 504), 2, 8, 18),
    (178, 0, (250, 116, 512, 501), 2, 8, 24),
    (179, 0, (250, 120, 512, 440), 2, 8, 21),
    (183, 0, (197, 198, 350, 640), 1, 4, 33),
    (219, 0, (211, 191, 650, 527), 1, 7, 13),
    (265, 0, (183.5, 184, 397, 730), 1, 7, 31),
    (307, 0, (154, 264, 710, 508), 1, 11, 12),
    (337, 0, (189, 214, 671, 526), 1, 13, 14),
    (338, 0, (189, 214, 671, 526), 1, 13, 12),
    (353, 1, (213, 562, 391, 768), 1, 4, 13),
    (384, 0, (154, 199, 441, 750), 1, 7, 42),
    (385, 0, (213, 184, 389, 397), 1, 4, 12),
    (385, 1, (185, 547, 412, 692), 1, 4, 6),
]
# Separately transcribed anchors. Checking the numeric tokens alone would
# miss a wrong year, a swapped header or a quarantined result.
ANCHORS = [
    (155, 0, 29, 6, "52.2", {"year": 2022, "arithmetic_status": "rounded"}),
    (201, 0, 6, 4, "43,178", {"year": 2024}),
    (39, 0, 4, 1, "22.4", {"column_path": ["الشهر\nMonth", "ديسمبر", "Dec"]}),
    (
        110,
        0,
        9,
        2,
        "40,770",
        {
            "year": 2024,
            "row_labels": [
                {"row": 9, "column": 0, "value": "Al Batinah North + Al Batinah South"},
                {"row": 9, "column": 9, "value": "شمال الباطنة + جنوب الباطنة"},
            ],
        },
    ),
    (117, 0, 3, 1, "3,468", {"year": 2022, "column_path": ["الإستزراع", "Aquaculture"]}),
    (237, 0, 4, 2, "16,521.9", {"year": 2024, "section_row": 3}),
    (81, 0, 3, 9, "469", {"gender": "male", "nationality": "Omani", "year": 2024, "age_group": "15 -19"}),
    (94, 0, 2, 1, "26.8", {"unit": "%", "year": 2024}),
    (212, 0, 1, 1, "1,396,117", {"year": 2024}),
    (212, 0, 1, 2, "1,326,587", {"year": 2023}),
    (316, 0, 4, 1, "11,007", {"year": 2024}),
    (316, 0, 4, 2, "11,520", {"year": 2023}),
    (32, 0, 1, 0, "Muscat", {"column_path": ["Wilayat"]}),
    (33, 0, 1, 0, "Sohar", {"column_path": ["Wilayat"]}),
    (107, 0, 4, 1, "1,435,533", {"year": 2024}),
    (107, 1, 3, 1, "6,723", {"year": 2024}),
    (121, 0, 3, 1, "1,404", {"year": 2024}),
    (126, 0, 5, 1, "12.8", {"year": 2022, "unit": "%"}),
    (127, 0, 6, 1, "26.4", {"year": 2022, "unit": "%"}),
    (128, 0, 5, 1, "85.1", {"year": 2022, "unit": "%"}),
    (129, 0, 5, 1, "61.0", {"year": 2022, "unit": "%"}),
    (141, 0, 2, 2, "13,192.9", {"year": 2022}),
    (170, 0, 3, 1, "8,148", {"year": 2024}),
    (170, 1, 3, 1, "428,866", {"year": 2024}),
    (177, 0, 1, 2, "115,755", {"year": 2022}),
    (177, 0, 3, 2, "130,668", {"year": 2024}),
    (179, 0, 10, 10, "18", {}),
    (183, 0, 1, 1, "1,796,600", {"year": 2022}),
    (202, 0, 5, 1, "5,849,211", {"parent_section_row": 1, "section_row": 4}),
    (204, 0, 2, 2, "29", {"column_path": ["December"]}),
    (211, 0, 3, 1, "143,557", {"year": 2024}),
    (218, 0, 3, 1, "28", {"year": 2024}),
    (219, 0, 4, 1, "5,099", {}),
    (230, 0, 4, 4, "14,234.5", {"year": 2024}),
    (233, 0, 2, 4, "11,895.1", {"year": 2024}),
    (260, 0, 2, 1, "40.3", {"year": 2024, "unit": "%"}),
    (265, 0, 2, 1, "93.2", {"year": 2024}),
    (278, 0, 4, 1, "58", {"year_row": None}),
    (286, 0, 1, 1, "9,155", {"year": 2022}),
    (286, 1, 1, 1, "7.85", {"year": 2024}),
    (287, 0, 2, 1, "Omani", {"column_path": ["Nationality"]}),
    (322, 0, 2, 1, "2,513", {}),
    (324, 0, 2, 1, "44,216", {}),
    (337, 0, 4, 12, "95", {"gender": "male", "nationality": "Omani"}),
    (354, 0, 3, 1, "31.7", {"year": 2024, "unit": "%"}),
    (355, 0, 3, 1, "47", {"year": 2024, "unit": "%"}),
    (362, 0, 1, 1, "12", {"year": 2019}),
    (363, 0, 1, 1, "31", {"year": 2024}),
    (384, 0, 2, 1, "4,601", {"year": 2024}),
    (385, 0, 2, 1, "50.5", {"year": 2024}),
]


# These fragments contain prose, captions, a note, or an off-page border.
# Check that the corresponding page still has its source text.
TEXT = {
    37: "www.data.gov.om",
    161: "www.data.gov.om",
    215: "www.data.gov.om",
    224: "المدخرات المحلية",
    225: "الأنشطة النفطية",
    226: "الطلب النهائي",
    228: "National Accounts Indicators",
    229: "National Accounts Indicators",
    234: "مجموع مساهمة",
    243: "Contd 9 - 13",
    256: "www.data.gov.om",
    360: "والمساجد بالسلطنة",
}
# Releasing any of these needs new independent evidence and a fixture change.
QUARANTINE = {109, 209, 283}
VISUAL_PAGES = {194, 308}
HELD_FRAGMENTS = {"page:201:table:1", "page:185:table:0", "page:186:table:0"}


def expected_exclusions(table: dict[str, Any], row: int) -> set[int]:
    """Independent physical coordinates for the pinned edition, including earlier pages."""
    locator = table["locator"]
    if locator == "page:283:table:2" or (locator == "page:201:table:1" and row == 10):
        return {c for c, v in enumerate(table["cells"][row]) if v.strip()}
    if locator == "page:109:table:0" and (4 <= row <= 13 or row == 15):
        return {2}
    if locator == "page:185:table:0" and row in {1, 16, 23, 30, 37}:
        return {1}
    if locator == "page:186:table:0" and row in {1, 8, 15}:
        return {1}
    if locator == "page:207:table:0":
        if 2 <= row <= 14:
            return {1, 2}
        if 16 <= row <= 28:
            return {1, 3}
        if 30 <= row <= 42:
            return {1}
    if locator == "page:209:table:0" and 2 <= row <= 14:
        return {2, 5}
    if locator == "page:283:table:0" and 3 <= row <= 12:
        return {7}
    return set()


def audit_review(
    data: dict[str, Any],
    tables: dict[int, list[dict[str, Any]]],
    facts: dict[tuple[str, int, int], dict[str, Any]],
    failures: list[list[Any]],
) -> dict[str, Any]:
    cases = json.loads(Path(__file__).with_name("yearbook_review.json").read_text("utf8"))
    pages = {int(key.split(":")[1]) for key, _, _ in cases}
    if len(cases) != 106 or len({c[0] for c in cases}) != 106 or len(pages) != 62:
        raise ValueError("Incomplete review fixture")
    review = []
    for key, box, reasons in cases:
        page = int(key.split(":")[1])
        region = pymupdf.Rect(box)
        matches = [
            t for t in tables.get(page, []) if (region & pymupdf.Rect(t["bbox"])).get_area() >= 0.75 * region.get_area()
        ]
        targets = [t["locator"] for t in matches]
        if page in TEXT:
            text = " ".join(
                p["text"]
                for p in data["passages"]
                if p["page"] == page and not p.get("table_id") and not p.get("requires_review")
            )
            status = "off_page" if page == 228 else "text"
            if matches or TEXT[page] not in " ".join(text.split()):
                failures.append([key, "text or caption missing or still classified as table"])
        elif page in VISUAL_PAGES:
            # Retain the original fragment coordinates alongside the visual source.
            status = "map_component" if page == 308 else "pie_frame"
            targets = []
            for f in data["figures"]:
                chart = f.get("chart_data", {})
                if f["page"] != page or f.get("requires_review"):
                    continue
                for fragment in chart.get("fragments", []) + [chart.get("frame", {})]:
                    if (
                        fragment.get("locator") == key
                        and (region & pymupdf.Rect(fragment["bbox"])).get_area() >= 0.95 * region.get_area()
                    ):
                        targets.append(f["locator"])
            if matches or len(targets) != 1:
                failures.append([key, "visual component missing or duplicated"])
        elif len(matches) != 1:
            status = "unmatched"
            failures.append([key, "ambiguous or missing region", targets])
        else:
            t = matches[0]
            status = t["review_scope"] if t["requires_review"] else "recovered"
            if t["requires_review"] != (page in QUARANTINE or key in HELD_FRAGMENTS):
                failures.append([key, "unexpected status", status])
        review.append(
            dict(
                source=key,
                previous_reasons=reasons,
                status=status,
                targets=targets,
                current_reasons=[reason for t in matches for reason in t["review_reasons"]],
            )
        )
    by_id = {t["id"]: t for t in data["tables"]}
    passages = {p["id"]: p for p in data["passages"]}
    # Check the two known copies independently of table IDs. These originally
    # entered retrieval as prose while their parent rows were withheld.
    blocked_copies = []
    for p in data["passages"]:
        if p["page"] != 283 or p.get("table_id"):
            continue
        tokens = set(re.findall(r"\d[\d,]*", p["text"]))
        if not ({"36,664", "2,737"} <= tokens or {"234,916", "7,398"} <= tokens):
            continue
        blocked_copies.append(p["locator"])
        if (
            not p.get("requires_review")
            or any(data["index"].get(p["id"], {}).values())
            or not any(
                by_id.get(ref["table_id"], {}).get("locator") == "page:283:table:2"
                for ref in p.get("review_sources", [])
            )
        ):
            failures.append([p["locator"], "quarantined table copied into prose"])
    if (
        len(facts) != len(data["table_facts"])
        or len(by_id) != len(data["tables"])
        or len(passages) != len(data["passages"])
    ):
        failures.append(["duplicate coordinates or ids"])
    for p in passages.values():
        if "table_id" in p:
            parent = by_id.get(p["table_id"])
            if not parent or p["id"] not in parent["passage_ids"]:
                failures.append([p["id"], "review or parent mismatch"])
    for (tid, r, c), f in facts.items():
        t = by_id.get(tid)
        p = passages.get(f["passage_id"], {})
        if (
            not t
            or p.get("requires_review")
            or c in p.get("excluded_columns", [])
            or not 0 < f.get("confidence", 0) <= 1
            or p.get("table_id") != tid
            or p.get("row") != r
            or not 0 <= r < len(t["cells"])
            or not 0 <= c < len(t["cells"][r])
            or f["value"] != t["cells"][r][c]
            or f["column_path"] != t["column_paths"][c]
            or f["id"] not in data["index"].get(f["passage_id"], {}).get("table_facts", [])
        ):
            failures.append([tid, r, c, "broken fact provenance"])
    for t in data["tables"]:
        if not t["passage_ids"] or any(passages.get(pid, {}).get("table_id") != t["id"] for pid in t["passage_ids"]):
            failures.append([t["locator"], "missing or detached passages"])
        if t["requires_review"]:
            if t["page"] not in QUARANTINE and t["locator"] not in HELD_FRAGMENTS | {"page:207:table:0"}:
                failures.append([t["locator"], "new quarantine outside baseline"])
        row_passages = {passages[pid].get("row"): passages[pid] for pid in t["passage_ids"] if pid in passages}
        quality = {item["row"]: item for item in t["row_quality"]}
        for r, row in enumerate(t["cells"]):
            if r in t["header_rows"] + t["context_rows"] or not any(v.strip() for v in row):
                continue
            excluded = expected_exclusions(t, r)
            p = row_passages.get(r, {})
            q = quality.get(r, {})
            held = all(c in excluded for c, v in enumerate(row) if v.strip())
            if (
                p.get("requires_review") != held
                or p.get("excluded_columns") != sorted(excluded)
                or q.get("excluded_columns") != sorted(excluded)
                or q.get("confidence") != p.get("confidence")
                or q.get("status") != ("withheld" if held else "partial" if excluded else "ready")
            ):
                failures.append([t["locator"], r, "row exclusions or confidence changed"])
            for c, value in enumerate(row):
                if not value.strip():
                    continue
                fact = facts.get((t["id"], r, c))
                if c in excluded:
                    label = " / ".join(t["column_paths"][c])
                    if fact or q["cell_confidence"][c] != 0 or (not held and f"{label}: {value}" in p.get("text", "")):
                        failures.append([t["locator"], r, c, "excluded value released"])
                elif not fact or fact["confidence"] != q["cell_confidence"][c]:
                    failures.append([t["locator"], r, c, "missing or incorrectly scored cell"])
    conflicts = sorted(
        (t["page"], *a["target"], a["observed"], a["expected"])
        for t in data["tables"]
        for a in t["checks"]
        if a["status"] == "mismatch"
    )
    if conflicts != [
        (109, 15, 2, "8323.1", "8322.7"),
        (186, 15, 1, "7939881", "7939882"),
        (201, 10, 1, "648", "649"),
        (207, 14, 1, "32903", "32904"),
        (207, 14, 2, "30138", "30139"),
        (207, 28, 1, "1659", "1658"),
        (207, 28, 3, "1977", "1974"),
        (207, 42, 1, "3461", "3462"),
        (209, 14, 2, "350346", "350345"),
        (209, 14, 5, "341826", "341827"),
        (283, 12, 7, "207413", "207415"),
    ]:
        failures.append(["unexpected arithmetic conflicts", conflicts])
    continued = [
        a
        for t in tables.get(90, [])
        for a in t["checks"]
        if a["rule"] == "continued_column_total"
        and a["status"] == "exact"
        and by_id[a["previous_table_id"]]["page"] == 89
    ]
    if len(continued) != 9:
        failures.append(["continued totals", len(continued)])
    # Printed regional aggregates span two pages. Repeated country names and
    # A/B subtotals must never contribute to the annual grand totals.
    for page, columns, first_rows, sums in (
        (186, (1, 2, 3), (1, 16, 23, 30, 37), ("7939882", "7377134", "7728814")),
        (188, (2, 4, 6), (1, 15, 22, 29, 36), ("16712874", "14909452", "14831330")),
    ):
        if not tables.get(page - 1) or not tables.get(page):
            failures.append([page, "missing regional table"])
            continue
        previous, current = tables[page - 1][0], tables[page][0]
        checks = [a for a in current["checks"] if a["rule"] == "hierarchical_column_total"]
        if len(checks) != len(columns):
            failures.append([page, "regional total count", len(checks)])
            continue
        for c, expected, check in zip(columns, sums, checks, strict=True):
            prior = {"table_id": previous["id"], "page": page - 1, "operands": [[r, c] for r in first_rows]}
            if (
                check.get("prior_operands") != [prior]
                or check["operands"] != [[1, c], [8, c]]
                or check["target"] != [15, c]
                or check["expected"] != expected
                or check["status"] != ("mismatch" if (page, c) == (186, 1) else "exact")
            ):
                failures.append([page, c, "regional total or source rows changed"])
    covered = {n for n, *_ in REGIONS + ANCHORS}
    if missing := sorted(pages - covered - set(TEXT) - QUARANTINE - VISUAL_PAGES):
        failures.append(["recovered pages with no semantic or numeric probes", missing])
    if not any(t["requires_review"] for t in tables.get(207, [])):
        failures.append(["monthly discrepancies released on page 207"])
    return dict(
        pages=len(pages),
        regions=len(review),
        sampled_pages=sorted(pages & covered),
        held_pages=sorted({t["page"] for t in data["tables"] if t["requires_review"]}),
        recovered_tables=len({target for r in review if r["status"] == "recovered" for target in r["targets"]}),
        status=Counter(r["status"] for r in review),
        facts_checked=len(facts),
        cells_withheld=sum(len(row["excluded_columns"]) for t in data["tables"] for row in t["row_quality"]),
        conflicts=conflicts,
        continued_totals=len(continued),
        cases=review,
        blocked_copies=blocked_copies,
    )


def _norm(label: str) -> str:
    return " ".join(label.casefold().split())


def _source_matches(groups: list, expected: list, objects: dict, regions: dict) -> bool:
    """Match every operand, ambiguous hit and abstention to its physical origin."""
    if [[list(hit[1:]) for hit in group] for group in groups] != expected:
        return False
    for group in expected:
        for locator in [
            v for hit in group for v in (hit[:2] if len(hit) == 4 and isinstance(hit[1], str) else hit[:1])
        ]:
            if locator not in regions:
                return False
            obj = objects.get(locator, {})
            if not obj.get("bbox") or obj.get("page") != int(locator.split(":")[1]):
                return False
            box = pymupdf.Rect(obj["bbox"])
            pinned = pymupdf.Rect(regions[locator])
            overlap = (box & pinned).get_area()
            if not overlap or overlap < 0.95 * (box.get_area() + pinned.get_area() - overlap):
                return False
    return True


def check_questions(data: dict[str, Any], failures: list[list[Any]]) -> dict[str, Any]:
    """Execute predefined semantic selectors without passing expected answers to lookup."""
    fixture = json.loads(Path(__file__).with_name("yearbook_questions.json").read_text("utf8"))
    sources = json.loads(Path(__file__).with_name("yearbook_sources.json").read_text("utf8"))
    if Counter(q[0] for q in fixture) != Counter(sources["questions"].keys()):
        raise ValueError("Every benchmark question needs a unique independent source reference")
    tables = {t["id"]: t for t in data["tables"]}
    objects = {v["locator"]: v for v in [*data["tables"], *data["figures"]]}
    ready = {p["id"] for p in data["passages"] if not p.get("requires_review")}
    items = []
    for f in data["table_facts"]:
        t = tables[f["table_id"]]
        if f["passage_id"] not in ready or "numeric_value" not in f:
            continue
        row = t["cells"][f["row"]]
        names = {_norm(row[0]), _norm(f.get("entity", "")), *(_norm(x["value"]) for x in f.get("row_labels", []))}
        section = t["cells"][f["section_row"]][0] if "section_row" in f else ""
        context = _norm(" ".join([*f["column_path"], section]))
        items.append(
            (
                t["page"],
                names,
                f.get("year"),
                context,
                f["numeric_value"],
                t["locator"],
                f["row"],
                f["column"],
                f["column_path"],
            )
        )

    def lookup(selector: list[Any]) -> list[tuple]:
        source, name, period, *terms = selector
        if source == "chart_only":
            obj = objects.get(name, {})
            lines = obj.get("chart_data", {}).get("series", [])
            # A source table does not make an unlabelled bar an exact reading.
            if any(
                not s.get("printed")
                and (
                    (_norm(period) in _norm(s["label"]) and s["method"] == "source_table")
                    or (s["method"] in {"geometry", "unresolved"} and obj.get("requires_review"))
                )
                for s in lines
            ):
                return [("abstain", name)]
            return []
        if source == "chart_source":
            hits = []
            for f in data["figures"]:
                chart = f.get("chart_data", {})
                periods = chart.get("categories", [])
                if (
                    f["page"] != terms[0]
                    or f.get("requires_review")
                    or f.get("passage_id") not in ready
                    or periods.count(period) != 1
                ):
                    continue
                i = periods.index(period)
                for line in chart["series"]:
                    if line.get("method") != "source_table" or _norm(name) not in _norm(line["label"]):
                        continue
                    ref = line["sources"][i]
                    t = objects[ref["locator"]]
                    for cell in data["table_facts"]:
                        if (
                            cell["table_id"] == t["id"]
                            and cell["row"] == ref["row"] - 1
                            and cell["passage_id"] in ready
                            and cell["value"] == line["values"][i]
                            and "numeric_value" in cell
                            and any(period in h for h in cell["column_path"])
                        ):
                            hits.append(
                                (cell["numeric_value"], f["locator"], t["locator"], cell["row"], cell["column"])
                            )
            return hits
        if source == "hold":
            obj = objects.get(name, {})
            reasons = obj.get("review_reasons", obj.get("verification", {}).get("reasons", []))
            if obj.get("requires_review") and period == "arithmetic_mismatch" and period in reasons:
                targets = {tuple(c["target"]) for c in obj["checks"] if c["status"] == "mismatch"}
                released = {(f["row"], f["column"]) for f in data["table_facts"] if f["table_id"] == obj["id"]}
                if (
                    targets
                    and not targets.intersection(released)
                    and all(c in expected_exclusions(obj, r) for r, c in targets)
                ):
                    return [("abstain", name)]
                return []
            if (
                obj.get("requires_review")
                and period in reasons
                and not ready.intersection(obj.get("passage_ids", [obj.get("passage_id")]))
                and not any(f["table_id"] == obj["id"] for f in data["table_facts"])
            ):
                return [("abstain", name)]
            return []
        hits = []
        if source in ("map", "pie"):
            for f in data["figures"]:
                chart = f.get("chart_data", {})
                if chart.get("kind") != source or f.get("requires_review") or f.get("passage_id") not in ready:
                    continue
                if source == "map" and chart.get("year") == period:
                    hits.extend(
                        (o["value"], f["locator"], o["locator"], o["sector"])
                        for o in chart["observations"]
                        if _norm(o["region"]) == _norm(name) and o["sector"] == terms[0]
                    )
                if source == "pie" and "customs outlets" in _norm(f["text"]) and str(period) in f["text"]:
                    hits.extend(
                        (r[1], f["locator"], r[0]) for r in f["visual_rows"][1:] if _norm(name) in _norm(r[0]).split()
                    )
            return hits
        return [
            (value, loc, r, c)
            for page, names, year, context, value, loc, r, c, path in items
            if page == source
            and year == period
            and _norm(name) in names
            and all(path == x["column_path"] if isinstance(x, dict) else _norm(x) in context for x in terms)
        ]

    results = []
    for question, expected, *selectors in fixture:
        evidence = [lookup(s) for s in selectors]
        answer = "ambiguous" if any(len(options) > 1 for options in evidence) else None
        if all(len(options) == 1 for options in evidence):
            answer = evidence[0][0][0]
            if len(evidence) == 2:
                answer = str(Decimal(answer) - Decimal(evidence[1][0][0]))
        source_ok = _source_matches(evidence, sources["questions"][question], objects, sources["regions"])
        passed = answer == expected and source_ok
        if not passed:
            failures.append(
                [question, "source mismatch" if not source_ok else "question mismatch", expected, answer, evidence]
            )
        results.append(
            dict(
                question=question,
                expected=expected,
                answer=answer,
                source_matched=source_ok,
                passed=passed,
                evidence=evidence,
            )
        )
    return dict(
        matched=sum(r["passed"] for r in results),
        expected=len(results),
        cases=results,
        sources_matched=sum(r["source_matched"] for r in results),
        answers_matched=sum(r["answer"] == r["expected"] for r in results),
    )


def check_visuals(data: dict[str, Any], failures: list[list[Any]]) -> dict[str, Any]:
    # Independent visual transcription from the two-color key, in
    # government/private order. Include zeroes and repeated counts.
    hospitals = {
        "Muscat": (11, 21),
        "Dhofar": (11, 3),
        "Musandam": (3, 0),
        "Al Buraymi": (2, 1),
        "AD Dakhliyah": (7, 1),
        "AL Batinah North": (5, 5),
        "AL Batinah South": (6, 2),
        "ASH Sharqiyah South": (4, 0),
        "ASH Sharqiyah North": (6, 0),
        "ADH Dhahirah": (2, 1),
        "AL Wusta": (3, 0),
    }
    expected = {
        (_norm(area), sector): str(values[i])
        for area, values in hospitals.items()
        for i, sector in enumerate(("Government Sector", "Private Sector"))
    }
    figures = [f for f in data["figures"] if f["role"] == "chart"]
    maps = [f for f in data["figures"] if f["page"] == 308 and f["role"] == "map"]
    eligible = {p["id"] for p in data["passages"] if not p.get("requires_review")}
    observations = maps[0]["chart_data"]["observations"] if len(maps) == 1 else []
    actual = {(_norm(o["region"]), o["sector"]): o["value"] for o in observations}
    if len(observations) != 22 or actual != expected or maps[0].get("passage_id") not in eligible:
        failures.append(["map legend, sector or value mismatch"])
    for o in observations:
        red, green, blue = o["color"]
        if (o["sector"] == "Government Sector" and not blue > green > red) or (
            o["sector"] == "Private Sector" and not green > blue > red
        ):
            failures.append(["map legend color", o["region"]])
    if any(
        p["page"] == 308 and p["id"] in eligible and not p.get("figure_id") and re.search(r"(?m)^\d{1,2}$", p["text"])
        for p in data["passages"]
    ):
        failures.append(["unbound map values in text"])
    if 25 not in data["quality_report"]["unresolved_pages"] or not any(f["page"] == 25 for f in data["figures"]):
        failures.append(["raster map missing or unexpectedly released"])
    if len(figures) != 30:
        failures.append(["chart count", len(figures)])
    # Freeze a check on every admitted chart, including decreasing year axes.
    anchors = {
        (104, 1): ("2024", "312"),
        (105, 1): ("2024", "3,935"),
        (116, 1): ("2024", "82.3", "693.0"),
        (134, 1): ("2024", "1,589,622.4", "411,015.9"),
        (135, 1): ("2024", "363.3", "80.8"),
        (150, 1): ("2024", "519.7", "829.1"),
        (176, 1): ("Crude Oil", "39"),
        (193, 2): ("Arab Countries", "50.5"),
        (193, 4): ("Others", "33.3"),
        (194, 2): ("Sea", "66.1"),
        (216, 1): ("2024", "5,114", "1,238"),
        (217, 1): ("2024", "582", "5,344"),
        (228, 1): ("2015", "30,264.3", "32,967.9"),
        (229, 1): ("2020", "29,187.2", "33,611.2"),
        (257, 1): ("2019", "10,588.7", "13,211.2"),
        (258, 1): ("2024", "12,781.1", "12,241.4"),
        (324, 1): ("24/23", "141,277"),
        (277, 1): ("2024", "7,095", "24,869"),
        (293, 1): ("2024", "0.6"),
        (293, 2): ("2024", "0.3"),
        (345, 1): ("2024", "1.0", "4.5"),
        (346, 1): ("2024", "1,854", "1,936"),
    }
    matched = 0
    for (page, index), (label, *values) in anchors.items():
        locator = f"page:{page}:figure:{index}"
        candidates = [
            f
            for f in figures
            if f["locator"] == locator and not f["requires_review"] and f.get("passage_id") in eligible
        ]
        if len(candidates) != 1 or not any(
            label in row[0] and row[1:] == values for row in candidates[0]["visual_rows"][1:]
        ):
            failures.append([locator, "chart anchor mismatch"])
        else:
            matched += 1
    held = {
        (149, 1),
        (175, 1),
        (193, 1),
        (193, 3),
        (194, 1),
        (205, 1),
        (205, 2),
        (276, 1),
    }
    if {f["locator"] for f in figures if f["requires_review"]} != {f"page:{n}:figure:{i}" for n, i in held}:
        failures.append(["unexpected chart quarantine set"])
    for f in figures:
        if f["page"] in {257, 258, 324}:
            finance = f["page"] in {257, 258}
            series = f["chart_data"]["series"]
            if (
                f["verification"]["source_values_checked"] != (10 if finance else 5)
                or any(s.get("method") != "source_table" for s in series)
                or (
                    finance
                    and any(s.get("source_divisor") != 1000 or s.get("source_unit") != "Mn. R.O" for s in series)
                )
            ):
                failures.append([f["locator"], "missing scaled or academic sources"])
        if f["page"] in (345, 346):
            # Both plots use the five columns on physical page 346, in reverse order.
            expected_rows, expected_values = {
                345: ([17, 16], [["1.0", "5.7"], ["1.2", "6.0"], ["1.1", "4.2"], ["1.0", "3.8"], ["1.0", "4.5"]]),
                346: (
                    [23, 27],
                    [
                        ["1,341", "1,365"],
                        ["1,539", "1,621"],
                        ["1,877", "2,080"],
                        ["2,040", "2,129"],
                        ["1,854", "1,936"],
                    ],
                ),
            }[f["page"]]
            rows = [[str(year), *values] for year, values in enumerate(expected_values, 2020)]
            series = f["chart_data"]["series"]
            if (
                f["visual_rows"][1:] != rows
                or len(series) != 2
                or any(
                    s.get("sources") != [{"locator": "page:346:table:0", "row": r + 1}] * 5
                    for s, r in zip(series, expected_rows, strict=True)
                )
            ):
                failures.append([f["locator"], "annual chart evidence mismatch"])
        if not f.get("verification") or (f["requires_review"] and f.get("passage_id") in eligible):
            failures.append([f["locator"], "missing verification or unsafe chart passage"])
        series = f["chart_data"].get("series", [])
        if not series and not f["requires_review"]:
            failures.append([f["locator"], "chart without series passed as exact"])
        if any(s.get("method") in ("geometry", "unresolved") for s in series) and not f["requires_review"]:
            failures.append([f["locator"], "geometry passed as exact"])
    trade = [f for f in figures if f["page"] == 175]
    lines = trade[0]["chart_data"]["series"] if len(trade) == 1 else []
    labels = ["الواردات السلعية / Merchandise Imports", "الصادرات السلعية / Merchandise Exports"]
    if len(lines) != 2 or {s["label"] for s in lines} != set(labels):
        failures.append(["trade series labels"])
    else:
        for s in lines:
            idx = 0 if s["color"][1] > s["color"][2] else 1
            if s["label"] != labels[idx] or s.get("legend", {}).get("label") != labels[idx]:
                failures.append(["trade legend color mismatch", s["label"]])
    return dict(
        charts=len(figures),
        chart_anchors_matched=matched,
        chart_anchors_expected=len(anchors),
        charts_held=sum(bool(f["requires_review"]) for f in figures),
        hospital_values_matched=sum(actual.get(key) == v for key, v in expected.items()),
        hospital_values_expected=22,
        raster_map_page=25,
        series=[s["label"] for s in lines],
    )


def run(source: Path, export: Path) -> dict[str, Any]:
    data = json.loads(export.read_text("utf8"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != "40496e0844de7d59534306aae444780346195a11c3415667d367dc45203ec452" or data["document"]["id"] != digest:
        raise ValueError("Expected the Oman 2025 benchmark PDF and its matching export")
    tables = {}
    for t in data["tables"]:
        tables.setdefault(t["page"], []).append(t)
    facts = {(f["table_id"], f["row"], f["column"]): f for f in data["table_facts"]}
    counts = {}
    failures = []
    if data["quality_report"]["partial"] or data["quality_report"]["selected_pages"] != 386:
        failures.append(["incomplete book"])
    retrieval = export.with_name("retrieval_passages.jsonl")
    eligible = [p for p in data["passages"] if not p.get("requires_review")]
    if retrieval.is_file():
        with retrieval.open(encoding="utf8") as stream:
            if any(actual != expected for actual, expected in zip_longest(map(json.loads, stream), eligible)):
                failures.append(["retrieval JSONL does not match eligible evidence"])
    annual_cells = 0
    with pymupdf.open(source) as pdf:
        # Check the actual 5 x 4 data points, independent of the reconstructed
        # visual series. The first year was previously merged into "Item".
        words = pdf[345].get_text("words")
        annual = [t for t in tables.get(346, []) if t["locator"] == "page:346:table:0"]
        for row, y in [(16, 388), (17, 401), (23, 493), (27, 548)]:
            for col, x in enumerate((211, 257, 298, 339, 380), 1):
                printed = [v for a, b, c, d, v, *_ in words if abs((a + c) / 2 - x) < 3 and abs((b + d) / 2 - y) < 3]
                if (
                    len(annual) == 1
                    and len(printed) == 1
                    and facts.get((annual[0]["id"], row, col), {}).get("value") == printed[0]
                    and facts[(annual[0]["id"], row, col)].get("year") == 2025 - col
                ):
                    annual_cells += 1
                else:
                    failures.append([346, row, col, "annual source cell mismatch"])
        for number, idx, r, c, expected, _ in ANCHORS:
            page = pdf[number - 1]
            if idx >= len(tables.get(number, [])):
                continue
            box = pymupdf.Rect(tables[number][idx]["bbox"])
            if not any(
                v == expected and pymupdf.Point((x + x1) / 2, (y + y1) / 2) * page.rotation_matrix in box
                for x, y, x1, y1, v, *_ in page.get_text("words")
            ):
                failures.append([number, idx, r, c, "anchor absent in source region"])
        for number, idx, box, start, end, nrows in REGIONS:
            page = pdf[number - 1]
            points = []
            for x0, y0, x1, y1, token, *_ in page.get_text("words"):
                center = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2) * page.rotation_matrix
                if center in pymupdf.Rect(box) and re.fullmatch(r"-?\d[\d,.]*|-", token):
                    points.append((center.y, center.x, token))
            points.sort()
            width = end - start
            key = f"{number}/{idx}"
            if len(points) != width * nrows or len(tables.get(number, [])) <= idx:
                failures.append([key, "region cardinality", len(points), width * nrows])
                continue
            t = tables[number][idx]
            rows = [i for i, row in enumerate(t["cells"]) if i not in t["header_rows"] + t["context_rows"] and any(row)]
            if number == 155:
                rows = list(range(18, 31))  # Rural system, January through total.
            if number in (201, 237, 293):
                # Section headings occupy their own rows in these panels.
                rows = [i for i in rows if any(t["cells"][i][start:end])]
            if len(rows) < nrows or t["requires_review"]:
                failures.append([key, "missing or quarantined rows"])
                continue
            counts[key] = 0
            for i, r in enumerate(rows[:nrows]):
                row = sorted(points[i * width : (i + 1) * width], key=lambda v: v[1])
                for c, (_, _, expected) in enumerate(row, start):
                    value = facts.get((t["id"], r, c), {}).get("value")
                    if expected != value:
                        failures.append([key, r, c, expected, value])
                    else:
                        counts[key] += 1
    anchors = 0
    for page, index, r, c, expected, fields in ANCHORS:
        available = tables.get(page, [])
        t = available[index] if index < len(available) else {}
        fact = facts.get((t.get("id"), r, c), {})
        if fact.get("value") != expected or any(fact.get(k) != v for k, v in fields.items()):
            failures.append([page, index, r, c, "anchor mismatch"])
        else:
            anchors += 1
    return {
        "source_sha256": digest,
        "matched_by_region": counts,
        "matched": sum(counts.values()),
        "expected": sum((end - start) * nrows for _, _, _, start, end, nrows in REGIONS),
        "anchors_matched": anchors,
        "anchors_expected": len(ANCHORS),
        "annual_cells_matched": annual_cells,
        "annual_cells_expected": 20,
        "retrieval_rows_checked": len(eligible) if retrieval.is_file() else None,
        "review": audit_review(data, tables, facts, failures),
        "questions": check_questions(data, failures),
        "visuals": check_visuals(data, failures),
        "failures": failures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = run(args.pdf, args.evidence)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
        report["review"].pop("cases")
        report["questions"].pop("cases")
    print(json.dumps(report, indent=2))
    raise SystemExit(int(bool(report["failures"])))
