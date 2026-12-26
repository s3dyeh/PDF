import json
from itertools import combinations
from pathlib import Path
from random import Random

import pytest

from s3dyeh import Page, ParseResult, Table, defaults, plan_statistical_review
from s3dyeh.review_plan import _solve


def test_two_failed_breakdowns_share_one_inspection_without_releasing_cells(tmp_path: Path) -> None:
    paths = [["Age Group"]] + [
        [k, v] for k in ("Grand Total", "Expatriate", "Omani") for v in ("Total", "Female", "Male")
    ]
    rows = [
        ["Age Group"] + ["Total", "Female", "Male"] * 3,
        ["15-19", "١٣", "6", "6", "7", "3", "4", "5", "3", "2"],
    ]
    table = Table(1, "t", None, "", rows, 1, paths, "t.csv")
    doc = ParseResult([Page(0, "", "extracted", [table])])
    evidence = doc.pre_ingest()
    plan = evidence.quality_report["statistical_review"]
    assert plan["mismatches"] == 2 and plan["candidate_cells"] == 5
    assert plan["status"] == "optimal" and plan["selected_cells"] == plan["lower_bound"] == 1
    (cell,) = plan["cells"]
    assert (cell["page"], cell["locator"], cell["row"], cell["column"]) == (1, "t", 1, 1)
    assert [c["rule"] for c in cell["checks"]] == ["gender_total", "nationality_total"]
    from s3dyeh.gradio_ui import _review_items

    (item,) = _review_items(doc)
    assert (item.locator, item.cell, item.value, item.reasons) == ("t", (1, 1), "١٣", ("gender_total", "nationality_total"))
    assert evidence.tables[0]["cells"][1][1] == "١٣"
    assert evidence.tables[0]["row_quality"][0]["excluded_columns"] == [1, 2, 3, 4, 7]
    assert {f["column"] for f in evidence.table_facts} == {0, 5, 6, 8, 9}
    assert "Check this cell first" not in evidence.rag_markdown()
    assert evidence.rag_markdown(include_review=True).count("Check this cell first") == 1
    assert plan == doc.pre_ingest(build_graph=False, extract_table_facts=False).quality_report["statistical_review"]
    folder = evidence.save(tmp_path / "export")
    assert json.loads((folder / "quality_report.json").read_bytes())["statistical_review"] == plan
    data = json.loads(evidence.to_json())
    del data["quality_report"]["statistical_review"]
    assert plan_statistical_review(data) == plan


@pytest.mark.parametrize("legacy", [True, False])
def test_shared_operand_on_an_earlier_page_is_one_cell(legacy: bool) -> None:
    ref = {"table_id": "a", "operands": [[1, 2]]}
    earlier = {"previous_table_id": "a", "previous_operands": [[1, 2]]} if legacy else {"prior_operands": [ref]}
    first = {"status": "mismatch", "rule": "gender_total", "target": [1, 1], "operands": [[1, 2], [1, 3]]}
    last = {"status": "mismatch", "rule": "continued_column_total", "target": [2, 2], "operands": [[1, 2]], **earlier}
    data = {
        "tables": [
            {"id": "a", "page": 1, "locator": "t1", "checks": [first], "linked_checks": [ref]},
            {"id": "b", "page": 2, "locator": "t2", "checks": [last]},
        ]
    }
    plan = plan_statistical_review(data)
    assert plan["mismatches"] == 2 and plan["candidate_cells"] == 5
    (cell,) = plan["cells"]
    assert (cell["table_id"], cell["row"], cell["column"]) == ("a", 1, 2)
    assert [c["table_id"] for c in cell["checks"]] == ["a", "b"]


def test_branching_improves_greedy_and_reports_an_unproven_bound_when_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    # Cell 0 touches four checks. Choosing it first would also require cells 1 and 2.
    checks = [
        {"status": "mismatch", "rule": "column_total", "target": [1, i + 3], "operands": [[1, c] for c in pair]}
        for i, pair in enumerate([(0, 1), (0, 1), (0, 2), (0, 2), (1, 9), (2, 10)])
    ]
    data = {"tables": [{"id": "a", "page": 1, "locator": "t", "checks": checks}]}
    greedy = plan_statistical_review(data, max_nodes=0)
    assert greedy["status"] == "feasible" and greedy["selected_cells"] == 3 and greedy["lower_bound"] == 2
    optimal = plan_statistical_review(data)
    assert optimal["status"] == "optimal" and optimal["search_nodes"] > 0
    assert {c["column"] for c in optimal["cells"]} == {1, 2}
    monkeypatch.setattr(defaults, "REVIEW_COMPONENT_LIMIT", 5)
    assert plan_statistical_review(data) == greedy


def test_against_exhaustive_search_on_small_incidence_matrices() -> None:
    rng = Random(272)
    for _ in range(150):
        n = rng.randint(2, 8)
        options = [set(rng.sample(range(n), rng.randint(1, n))) for _ in range(rng.randint(1, 12))]
        covers = {j: {i for i, row in enumerate(options) if j in row} for j in range(n)}
        optimum = next(
            size
            for size in range(1, n + 1)
            if any(all(row.intersection(pick) for row in options) for pick in combinations(range(n), size))
        )
        for budget in (0, 1, 1000):
            chosen, lower, nodes = _solve(options, covers, budget)
            assert all(row.intersection(chosen) for row in options)
            assert nodes <= budget and lower <= optimum <= len(chosen)
            if budget == 1000:
                assert lower == len(chosen) == optimum


def test_no_failed_checks_and_invalid_limits() -> None:
    data = {"tables": [{"id": "a", "checks": [{"status": "exact"}, {"status": "rounded"}]}]}
    plan = plan_statistical_review(data)
    assert plan["cells"] == [] and plan["status"] == "optimal" and plan["lower_bound"] == 0
    for limit in (-1, True, 1.5):
        with pytest.raises(ValueError):
            plan_statistical_review(data, max_nodes=limit)
