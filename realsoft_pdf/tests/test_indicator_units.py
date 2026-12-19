"""Statistical units can change within one table and even one column."""

import pytest

from realsoft_pdf import Block, Page, ParseResult, Table
from realsoft_pdf.semantic_facts import Unit, _measurement, _unit


def measure(
    name: str,
    *,
    section: tuple[str, ...] = (),
    value: str = "73",
    caption: str = "",
    column: str = "2022",
    context: dict[Unit, str] | None = None,
) -> dict:
    fact = {
        "value": value,
        "numeric_value": value.rstrip("%"),
        "column_path": [column],
        "section_labels": [{"row": 1, "column": i, "value": s} for i, s in enumerate(section)],
    }
    _measurement(fact, [name], context or {}, caption)
    return fact


@pytest.mark.parametrize(
    ("label", "code", "scale"),
    [
        ("Million cubic metres", "m3", 1000000),
        ("Mn. M3", "m3", 1000000),
        ("مليون مترمكعب", "m3", 1000000),
        ("جيجاوات ساعة", "GWh", 1),
        ("GWh", "GWh", 1),
        ("شخص / كم²", "density", 1),
        ("persons per km2", "density", 1),
        ("متر مكعب / يوم", "m3_day", 1),
        ("متر مكعب / سنة", "m3_year", 1),
        ("mg/m3", "mg_m3", 1),
    ],
)
def test_derived_unit_codes(label: str, code: str, scale: int) -> None:
    assert _unit(label) == Unit(code, scale)


def test_single_column_contains_energy_capacity_and_connections() -> None:
    heading = ("Electricity (GW/H)", "الكهرباء (جيجاوات / ساعة)")
    energy = measure("Distribution", section=heading)
    assert energy["unit_inferred"] and energy["unit_ar"] == "جيجاواط ساعة"
    assert energy["normalized_value"] == "73"
    assert measure("Capacity (MW)", section=heading)["unit_kind"] == "MW"
    assert measure("Connections (000)", section=heading)["normalized_value"] == "73000"
    assert "unit_kind" not in measure("Ramp (GW/h)")
    assert _unit("GW/h") is None
    water = measure("Production", section=("Water (Mn. M3)", "المياه (مليون متر مكعب)"))
    assert water["unit_kind"] == "m3" and water["normalized_value"] == "73000000"


def test_index_levels_are_distinct_from_weights_and_inflation() -> None:
    group = ("Consumer price index (base year 2017)",)
    assert measure("Food", section=group)["unit_kind"] == "index_points"
    assert "unit_kind" not in measure("Inflation", section=group)
    assert "unit_kind" not in measure("Food", section=group, column="Weights")
    assert measure("Inflation", value="3%", section=group)["unit_kind"] == "percent"
    assert "unit_kind" not in measure("Food", section=("Index",))


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("عدد المواليد", "count"),
        ("Number of visitors", "count"),
        ("Total fertility rate (births per woman (15-49 years))", "births_per_woman"),
        ("معدل الخصوبة الكلي (مولود لكل امرأة)", "births_per_woman"),
        ("Life expectancy (Years)", "year"),
        ("العمر المتوقع (سنة)", "year"),
    ],
)
def test_statement_has_own_unit(name: str, kind: str) -> None:
    assert measure(name)["unit_kind"] == kind


def test_reject_ambiguous_rates_and_non_integer_counts() -> None:
    assert "unit_kind" not in measure("عدد الوفيات لكل ألف")
    assert "unit_kind" not in measure("Number of cases per 1000")
    assert "unit_kind" not in measure("Number of births", value="3.5")
    assert "unit_kind" not in measure("Visitors", caption="occupancy rates", value="0.75")
    assert "unit_kind" not in measure("Region", caption="occupancy rates", value="105")
    assert "unit_kind" not in measure("Region", caption="employment rate")
    assert "unit_kind" not in measure("Cases", caption="notifiable infectious diseases")
    case = measure("Cases", caption="notifiable infectious diseases", section=("Monthly Notification",))
    assert case["unit_kind"] == "count" and case["unit_inferred"]


def test_unit_provenance_survives_retrieval_export() -> None:
    blocks = [
        Block(1, "title", None, "نسبة الإشغال حسب المنطقة\nOccupancy rates by region", role="caption"),
        Table(1, "t", None, "", [["Region", "2022", "2021"], ["West", "65.2", "59.7"]], 1, [], "t.csv"),
    ]
    evidence = ParseResult([Page(0, "", "extracted", blocks)]).pre_ingest()
    cell = next(f for f in evidence.retrieval_dict()["table_facts"] if f.get("year") == 2022)
    assert cell["unit"] == "%" and cell["unit_inferred"] and cell["unit_source"] == "caption"
    assert cell["value"] == cell["normalized_value"] == "65.2"


@pytest.mark.parametrize(("column", "unit"), [("Value", Unit("OMR", 1000)), ("Weight", Unit("ton", 1))])
def test_parenthetical_location_qualifier_preserves_measure(column: str, unit: Unit) -> None:
    cell = measure("Terminal (Passenger)", column=column, context={unit: "table"})
    assert cell["unit_source"] == "table"
    assert cell["unit_kind"] == ("currency" if unit.code == "OMR" else unit.code)
    assert cell["scale"] == unit.scale


def test_count_noun_in_column_remains_a_unit() -> None:
    assert measure("Terminal", column="Traffic (Passengers)")["unit_kind"] == "passenger"
    assert measure("Visitors (000)", context={Unit("count", 1): "caption"})["scale"] == 1000
