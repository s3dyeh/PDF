"""Deterministic evidence strength and coordinate-level exclusions for pre-ingestion."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .statistical_checks import Coord, check_positions, checked_cells, literal_number

Record = dict[str, Any]

# Ordinal evidence weights, not calibrated probabilities of correctness.
CONFIDENCE_POLICY = {"exact": 1.0, "rounded": 0.95, "unchecked": 0.85, "ocr_cap": 0.75, "withheld": 0.0}
_LOCAL = {"packed_numbers", "invalid_numeric_cell", "shared_numeric_cell", "uneven_rows", "arithmetic_mismatch"}


@dataclass
class TableQuality:
    """One record per physical table, including checks originating on later pages."""

    table: Record
    body: list[int]
    packed: set[Coord]
    dimensions: set[int]
    ocr: bool
    validated: dict[Coord, str] = field(default_factory=dict)
    invalid: set[Coord] = field(default_factory=set)
    shared: set[Coord] = field(default_factory=set)

    def assess(self) -> None:
        t = self.table
        reasons = t["review_reasons"]
        cells = t["cells"]
        checks = [*t["checks"], *t.get("linked_checks", [])]
        self.validated = checked_cells(checks)
        affected: dict[int, set[int]] = defaultdict(set)
        for check in checks:
            if check["status"] == "mismatch":
                for r, c in check_positions(check):
                    affected[r].add(c)
        # A valid printed share can still depend on a disputed denominator.
        for check in checks:
            if check.get("rule") == "female_share" and any(c in affected.get(r, ()) for r, c in check["operands"]):
                r, c = check["target"]
                affected[r].add(c)
        if affected and "arithmetic_mismatch" not in reasons:
            reasons.append("arithmetic_mismatch")
        t["requires_review"] = bool(reasons)
        # Header damage, shared context or a compromised label cannot be
        # isolated to a single value. These can change the meaning of later rows.
        body = set(self.body)
        width = len(t["column_paths"])
        packed_by_row: dict[int, set[int]] = defaultdict(set)
        for r, c in self.packed:
            packed_by_row[r].add(c)
        invalid_by_row: dict[int, set[int]] = defaultdict(set)
        for r, c in self.invalid:
            invalid_by_row[r].add(c)
        shared_by_row: dict[int, set[int]] = defaultdict(set)
        for r, c in self.shared:
            shared_by_row[r].add(c)
        global_risk = bool(set(reasons) - _LOCAL) or any(
            r not in body and (len(row) != width or r in packed_by_row) for r, row in enumerate(cells)
        )
        if any(
            r in packed_by_row or len(cells[r]) != width
            for r, _, height, _ in t["cellSpans"]
            if height > 1 and r in body
        ):
            global_risk = True

        rows = []
        for r in self.body:
            row = cells[r]
            populated = {i for i, v in enumerate(row) if v.strip()}
            blocked = set(affected[r]) | packed_by_row[r] | invalid_by_row[r] | shared_by_row[r]
            issues = []
            if affected[r]:
                issues.append("arithmetic_mismatch")
            if packed_by_row[r]:
                issues.append("packed_numbers")
            if invalid_by_row[r]:
                issues.append("invalid_numeric_cell")
            if shared_by_row[r]:
                issues.append("shared_numeric_cell")
            if len(row) != width:
                issues.append("uneven_rows")
            if global_risk:
                issues = list(reasons)
            for pct, amount in t["percentage_pairs"]:
                if amount in blocked and pct in populated:
                    blocked.add(pct)
            # Don't publish a label, a dash or a year as the sole survivor of
            # a damaged numeric row. Keep the complete row available for audit.
            if (
                global_risk
                or len(row) != width
                or blocked & self.dimensions
                or (
                    blocked
                    and not any(literal_number(row[c]) is not None for c in populated - blocked - self.dimensions)
                )
            ):
                blocked = populated
            status = "withheld" if blocked == populated else "partial" if blocked else "ready"
            scores = []
            for c in range(len(row)):
                score = CONFIDENCE_POLICY[self.validated.get((r, c), "unchecked")]
                if self.ocr:
                    score = min(score, CONFIDENCE_POLICY["ocr_cap"])
                scores.append(None if c not in populated else 0.0 if c in blocked else score)
            rows.append(
                {
                    "row": r,
                    "status": status,
                    "review_reasons": issues,
                    "excluded_columns": sorted(blocked),
                    "cell_confidence": scores,
                    "confidence": round(sum(s for s in scores if s is not None) / len(populated), 4),
                }
            )
        t["row_quality"] = rows
        t["review_scope"] = (
            "none" if not reasons else "partial" if any(row["status"] != "withheld" for row in rows) else "table"
        )
        scores = [s for row in rows for s in row["cell_confidence"] if s is not None]
        t["confidence"] = round(sum(scores) / len(scores), 4) if scores else 0.0
        t["ocr_page"] = self.ocr


def assess_tables(tables: list[TableQuality]) -> None:
    """Resolve links before publishing any row, even when fact extraction is off."""
    by_id = {q.table["id"]: q for q in tables}
    for quality in tables:
        table = quality.table
        for i, check in enumerate(table["checks"]):
            for ref in check.get("prior_operands", []):
                previous = by_id[ref["table_id"]]
                coords = ref["operands"]
                if not coords:
                    continue
                previous.table.setdefault("linked_checks", []).append(
                    {
                        "table_id": table["id"],
                        "page": table["page"],
                        "check_index": i,
                        "status": check["status"],
                        "operands": coords,
                    }
                )
    for quality in tables:
        quality.assess()
