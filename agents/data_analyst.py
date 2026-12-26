"""Agent 6: extracts numbers. The arithmetic is done here, in code, not by the model."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from itertools import combinations

from agents.base import AgentSpec
from models.research import Calculation, CalculationResult, Conflict, DataFindings, DataPoint
from tools.citation_manager import SourceRegistry, quote_in_text
from tools.numbers import unit_scale, values_in

SPEC = AgentSpec(
    key="data",
    name="Data-Analysis-Agent",
    description="You analyse the quantitative evidence.",
    instructions="""
Work on the subtasks marked [data]. Record the numbers that help answer the question, at most 8, as data
points with the exact quote that contains each. Give metrics, entities and periods the same names across sources so they
can be compared. Request calculations by data point id; software does the arithmetic, so never
compute or estimate a number yourself. If a source calls a number an estimate or a projection,
say so in the metric name. Describe trends only across periods you have data for, citing [S#].
""",
    output=DataFindings,
    shares_material=True,
)

CONFLICT_TOLERANCE = 0.05


def _states(quote: str, value: float, unit: str) -> bool:
    """Whether the quote gives this value, in the quote's own scale or the unit's."""
    asked = {abs(value), abs(value) * unit_scale(unit)}
    return any(math.isclose(abs(n), a, rel_tol=1e-6, abs_tol=1e-9) for n in values_in(quote) for a in asked)


def check_data_points(
    new: list[DataPoint], existing: list[DataPoint], registry: SourceRegistry
) -> tuple[list[DataPoint], dict[str, str], int]:
    """Keep numbers that are in their source. Returns (kept, old id -> new id, rejected)."""
    kept: list[DataPoint] = []
    ids: dict[str, str] = {}
    rejected = 0
    for point in new:
        source = registry.get(point.source_id)
        if not (
            source
            and math.isfinite(point.value)
            and quote_in_text(point.quote, source.content)
            and _states(point.quote, point.value, point.unit)
        ):
            rejected += 1
            continue
        same = next(
            (
                p
                for p in [*existing, *kept]
                if _key(p) == _key(point) and p.source_id == source.id and p.value == point.value
            ),
            None,
        )
        if same:
            ids[point.id] = same.id
            continue
        new_id = f"D{len(existing) + len(kept) + 1}"
        ids[point.id] = new_id
        kept.append(point.model_copy(update={"id": new_id, "source_id": source.id}))
    return kept, ids, rejected


def _key(point: DataPoint) -> tuple[str, ...]:
    names = (re.sub(r"\W+", " ", part.lower()).strip() for part in (point.metric, point.entity, point.period))
    # The unit keeps its symbols: dollars are not euros.
    return (*names, " ".join(point.unit.lower().split()))


def calculate(requests: list[Calculation], points: list[DataPoint], ids: dict[str, str]) -> list[CalculationResult]:
    """Do the requested sums on verified data points; skip any that would not be valid."""
    by_id = {p.id: p for p in points}
    results = []
    for request in requests:
        wanted = [ids[i] for i in request.inputs if i in ids]
        if len(wanted) != len(request.inputs) or len(set(wanted)) != len(wanted) or len(wanted) < 2:
            continue
        inputs = [by_id[i] for i in wanted if i in by_id]
        units = {p.unit.strip().lower() for p in inputs}
        pairwise = request.operation in ("difference", "percent_change", "ratio")
        if len(inputs) != len(wanted) or len(units) != 1 or (pairwise and len(inputs) != 2):
            continue
        values = [p.value for p in inputs]
        unit = inputs[0].unit
        if request.operation == "difference":
            value = values[1] - values[0]
        elif request.operation == "percent_change":
            if values[0] == 0:
                continue
            value, unit = (values[1] - values[0]) / abs(values[0]) * 100, "%"
        elif request.operation == "ratio":
            if values[1] == 0:
                continue
            value, unit = values[0] / values[1], "ratio"
        else:
            value = sum(values) / (len(values) if request.operation == "mean" else 1)
        results.append(
            CalculationResult(
                label=request.label,
                operation=request.operation,
                inputs=wanted,
                result=round(value, 4),
                unit=unit,
            )
        )
    return results


def numeric_conflicts(points: list[DataPoint]) -> list[Conflict]:
    """The same metric, entity, period and unit, reported differently by different sources."""
    groups: dict[tuple[str, ...], list[DataPoint]] = defaultdict(list)
    for point in points:
        # Without a period, two figures may simply be from different years.
        if point.period.strip():
            groups[_key(point)].append(point)
    conflicts = []
    for group in groups.values():
        for a, b in combinations(group, 2):
            largest = max(abs(a.value), abs(b.value))
            if a.source_id == b.source_id or largest == 0:
                continue
            if abs(a.value - b.value) / largest > CONFLICT_TOLERANCE:
                name = " ".join(x for x in (a.metric, a.entity, a.period) if x)
                conflicts.append(
                    Conflict(
                        description=(
                            f"{name}: {a.value:g} {a.unit} [{a.source_id}] versus {b.value:g} {b.unit} [{b.source_id}]"
                        ),
                        source_ids=[a.source_id, b.source_id],
                    )
                )
    return conflicts
