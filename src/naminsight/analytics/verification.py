"""Validate only known aggregate evidence. Raw cells never become commands or prose."""

from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction

from naminsight.analytics.catalog import MEASURES, Measure
from naminsight.analytics.compiler import needs_reconciliation, validate_intent
from naminsight.domain import Cell, DataError, Intent, Result


def _require(condition: bool) -> None:
    if not condition:
        raise DataError("verification_failed")


def _whole(value: object) -> int:
    if isinstance(value, Decimal):
        _require(value.is_finite() and value == value.to_integral_value())
    else:
        _require(type(value) is int)
    if isinstance(value, (int, Decimal)) and 0 <= value < 2**63:
        return int(value)
    raise DataError("verification_failed")


def _rounded(value: Fraction) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 80
        return (Decimal(value.numerator) / value.denominator).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )


def _check_bucket(intent: Intent, bucket: str) -> None:
    if intent.group_by == "tier":
        _require(bucket in {"Silver", "Gold", "Platinum"} and intent.tier in (None, bucket))
    elif intent.group_by == "status":
        _require(
            bucket in {"Completed", "Cancelled", "Pending"} and intent.status in (None, bucket)
        )
    else:
        try:
            first = date.fromisoformat(bucket + "-01")
        except ValueError as exc:
            raise DataError("verification_failed") from exc
        _require(first.isoformat()[:7] == bucket)
        if intent.start:
            _require(first >= intent.start.replace(day=1))
        if intent.end:
            _require(first < intent.end)


def _validate_row(intent: Intent, measure: Measure, row: dict) -> dict[str, int]:
    expected = {"n", "entities"}
    if measure.numerator == "total":
        expected.update({"total", "valued"})
    if "buyers" in (measure.numerator, measure.denominator):
        expected.update({"buyers", "attributed"})
    if measure.numerator == "resolved":
        expected.update({"known", "resolved"})
    if needs_reconciliation(intent):
        expected.add("cross_total")
    grouped = bool(intent.group_by or intent.compare)
    _require(row.keys() == expected | ({"bucket"} if grouped else set()))
    n = _whole(row["n"])
    _require(n == _whole(row["entities"]) and (n > 0 or not grouped))
    if not n and "total" in expected:
        _require(
            row["total"] is None and row.get("cross_total") is None and _whole(row["valued"]) == 0
        )
        raise DataError("empty_population")
    values = {key: _whole(row[key]) for key in expected}
    if "valued" in values:
        _require(values["valued"] == n)
    if "buyers" in values:
        _require(values["attributed"] == n)
        _require(values["buyers"] <= n and bool(values["buyers"]) == bool(n))
    if "known" in values:
        _require(values["known"] == n and values["resolved"] <= n)
    if "cross_total" in values:
        _require(values["total"] == values["cross_total"])
    return values


def _decompose(periods: list[dict[str, int]]) -> dict[str, Decimal]:
    if len(periods) < 2:
        raise DataError("empty_population")
    _require(len(periods) == 2)
    before, after = periods
    n0, n1 = before["n"], after["n"]
    a0, a1 = Fraction(before["total"], n0), Fraction(after["total"], n1)
    volume = (n1 - n0) * (a0 + a1) / 2
    average = (a1 - a0) * (n0 + n1) / 2
    delta = after["total"] - before["total"]
    _require(volume + average == delta)
    # Keep the displayed components additive even on exact half-cent ties.
    rounded_volume = _rounded(volume)
    return {
        "delta": Decimal(delta),
        "volume": rounded_volume,
        "average": Decimal(delta) - rounded_volume,
    }


def verify(intent: Intent, rows: list[dict]) -> Result:
    """The adapter must reject truncation before passing rows to this function."""
    validate_intent(intent)
    measure = MEASURES[intent.metric]
    group = "month" if intent.compare else intent.group_by
    if not rows and group:
        raise DataError("empty_population")
    _require(bool(group) or len(rows) == 1)
    checks = ["aggregate_shape", "distinct_grain"]
    if group:
        checks.append("group_domain")
    if measure.numerator == "total":
        checks.append("complete_amounts")
    if measure.numerator == "resolved":
        checks.append("known_ticket_status")
    if needs_reconciliation(intent):
        checks.append("exists_in_reconciliation")
    if measure.denominator:
        checks.append("positive_denominator")

    numer = denom = None
    output: list[tuple[Cell, ...]] = []
    periods: list[dict[str, int]] = []
    seen: set[str] = set()
    for row in rows:
        values = _validate_row(intent, measure, row)
        value: int | Decimal = values[measure.numerator]
        if measure.denominator:
            divisor = values[measure.denominator]
            if divisor == 0:
                raise DataError("empty_population")
            if not group:
                numer, denom = Decimal(value), Decimal(divisor)
            scale = 100 if measure.unit == "percent" else 1
            value = _rounded(Fraction(int(value) * scale, divisor))
        if group:
            bucket = row["bucket"]
            _require(isinstance(bucket, str) and bucket not in seen)
            _check_bucket(intent, bucket)
            seen.add(bucket)
            if intent.compare:
                _require(not output or bucket > output[-1][0])
                periods.append(values)
                output.append(
                    (bucket, values["n"], _rounded(Fraction(values["total"], values["n"])), value)
                )
            else:
                output.append((bucket, value))
        else:
            output.append((value,))

    columns: tuple[str, ...] = (group, intent.metric) if group else (intent.metric,)
    decomposition = None
    if intent.compare:
        columns = ("month", "order_count", "avg_order_value", "order_value")
        decomposition = _decompose(periods)
        checks.extend(["two_consecutive_months", "additive_decomposition"])
    return Result(
        columns=columns,
        rows=tuple(output),
        checks=tuple(checks),
        unit=measure.unit,
        numerator=numer,
        denominator=denom,
        decomposition=decomposition,
    )
