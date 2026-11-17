"""Compile typed requests into bound, aggregate-only statements for the reader."""

from functools import lru_cache

from pydantic import ValidationError
from sqlglot import exp, parse
from sqlglot.errors import SqlglotError

from naminsight.analytics.catalog import MEASURES, Catalog
from naminsight.domain import DataError, Intent, Query


def validate_intent(intent: Intent) -> None:
    try:
        # model_copy(update=...) bypasses Pydantic validators.
        Intent.model_validate(intent.model_dump(warnings=False), strict=True)
    except ValidationError as exc:
        raise DataError("invalid_intent") from exc
    if intent.start and intent.end and intent.start >= intent.end:
        raise DataError("invalid_intent")
    if intent.chart and not (intent.group_by or intent.compare):
        raise DataError("invalid_intent")
    if MEASURES[intent.metric].source == "support_tickets" and (
        intent.status
        or intent.open_only
        or intent.start
        or intent.end
        or intent.group_by not in (None, "tier")
    ):
        raise DataError("invalid_intent")
    if intent.compare:
        start, end = intent.start, intent.end
        if (
            intent.metric != "order_value"
            or intent.group_by not in (None, "month")
            or not start
            or not end
            or start.day != 1
            or end.day != 1
            or (end.year - start.year) * 12 + end.month - start.month != 2
        ):
            raise DataError("invalid_intent")


def needs_reconciliation(intent: Intent) -> bool:
    """The scalar demo total is checked with a second semi-join in the same snapshot."""
    return (
        intent.metric == "order_value"
        and intent.open_only
        and not intent.group_by
        and not intent.compare
    )


# The parser sees only compiler output. Both dialects use PostgreSQL's $n bind syntax.
_ALLOWED = (
    exp.Select,
    exp.Alias,
    exp.Column,
    exp.Identifier,
    exp.Literal,
    exp.Star,
    exp.Parameter,
    exp.From,
    exp.Table,
    exp.TableAlias,
    exp.Join,
    exp.Where,
    exp.And,
    exp.EQ,
    exp.Not,
    exp.Exists,
    exp.In,
    exp.Subquery,
    exp.GTE,
    exp.LT,
    exp.Cast,
    exp.DataType,
    exp.Group,
    exp.Order,
    exp.Ordered,
    exp.Count,
    exp.Sum,
    exp.Distinct,
    exp.Case,
    exp.If,
    exp.Substring,
    exp.TimeToStr,
    exp.TimestampTrunc,
    exp.Var,
)


@lru_cache(maxsize=256)
def _inspect(sql: str, n_params: int) -> frozenset[str]:
    """Cache only the fixed SQL shape. Permissions and schema are checked every time."""
    try:
        trees = parse(sql, read="postgres")
    except SqlglotError as exc:
        raise DataError("invalid_query") from exc
    if len(trees) != 1 or not isinstance(trees[0], exp.Select):
        raise DataError("invalid_query")
    tree = trees[0]
    if any(type(node) not in _ALLOWED for node in tree.walk()):
        raise DataError("invalid_query")
    if {p.this.name for p in tree.find_all(exp.Parameter)} != {str(i + 1) for i in range(n_params)}:
        raise DataError("invalid_query")
    views: dict[str, str] = {}
    for table in tree.find_all(exp.Table):
        if (
            table.db != "analytics"
            or table.catalog
            or views.setdefault(table.alias, table.name) != table.name
        ):
            raise DataError("invalid_query")
    return frozenset(f"{views.get(c.table)}.{c.name}" for c in tree.find_all(exp.Column))


def compile_query(catalog: Catalog, intent: Intent, dialect: str, missing: set[str]) -> Query:
    """Compile one statement. The caller owns row, byte and duration limits."""
    validate_intent(intent)
    if dialect not in ("postgres", "sqlite"):
        raise DataError("invalid_intent")
    measure = MEASURES[intent.metric]
    fact = catalog.views[measure.source]
    customer = catalog.views["customers"]
    ticket = catalog.views["support_tickets"]
    params: list[str] = []

    def bind(value: str) -> str:
        params.append(value)
        return f"${len(params)}"

    def field(name: str) -> str:
        return f'f."{fact.columns[name]}"'

    source = f'FROM "analytics"."{fact.name}" AS f'
    group = "month" if intent.compare else intent.group_by
    tier = f'c."{customer.columns["tier"]}"'
    if intent.tier or group == "tier":
        source += (
            f' JOIN "analytics"."{customer.name}" AS c'
            f' ON c."{customer.columns["id"]}" = {field("customer_id")}'
        )
    conditions: list[str] = []
    if intent.status:
        conditions.append(f"{field('status')} = {bind(intent.status)}")
    if intent.tier:
        conditions.append(f"{tier} = {bind(intent.tier)}")
    for op, boundary in ((">=", intent.start), ("<", intent.end)):
        if boundary:
            date = bind(boundary.isoformat())
            if dialect == "postgres":
                date = f"CAST(CAST({date} AS TEXT) AS DATE)"
            conditions.append(f"{field('order_date')} {op} {date}")
    if intent.metric == "open_tickets":
        conditions.append(f"NOT {field('resolved')}")

    def filtered(extra: str = "") -> str:
        clauses = conditions + ([extra] if extra else [])
        return source + (" WHERE " + " AND ".join(clauses) if clauses else "")

    columns: list[str] = []
    grouping = "1"
    if group == "month":
        date_field = field("order_date")
        if dialect == "postgres":
            # Sort four-byte dates, then format the much smaller set of buckets.
            grouping = f"CAST(DATE_TRUNC('month', CAST({date_field} AS TIMESTAMP)) AS DATE)"
            month = f"TO_CHAR({grouping}, 'YYYY-MM')"
        else:
            month = f"SUBSTR({date_field}, 1, 7)"
        columns.append(f"{month} AS bucket")
    elif group:
        columns.append(f"{tier if group == 'tier' else field('status')} AS bucket")

    columns.extend(["COUNT(*) AS n", f"COUNT(DISTINCT {field('id')}) AS entities"])
    if measure.numerator == "total":
        columns.extend([f"SUM({field('amount')}) AS total", f"COUNT({field('amount')}) AS valued"])
    if "buyers" in (measure.numerator, measure.denominator):
        columns.extend(
            [
                f"COUNT(DISTINCT {field('customer_id')}) AS buyers",
                f"COUNT({field('customer_id')}) AS attributed",
            ]
        )
    if measure.numerator == "resolved":
        columns.extend(
            [
                f"COUNT(CASE WHEN {field('resolved')} THEN 1 END) AS resolved",
                f"COUNT({field('resolved')}) AS known",
            ]
        )

    membership = ""
    if intent.open_only:
        customer_id = field("customer_id")
        ticket_owner = f't."{ticket.columns["customer_id"]}"'
        open_tickets = (
            f'FROM "analytics"."{ticket.name}" AS t WHERE NOT t."{ticket.columns["resolved"]}"'
        )
        membership = f"EXISTS (SELECT 1 {open_tickets} AND {ticket_owner} = {customer_id})"
        if needs_reconciliation(intent):
            alternative = filtered(f"{customer_id} IN (SELECT {ticket_owner} {open_tickets})")
            columns.append(f"(SELECT SUM({field('amount')}) {alternative}) AS cross_total")
    sql = "SELECT " + ", ".join(columns) + " " + filtered(membership)
    if group:
        sql += f" GROUP BY {grouping} ORDER BY 1"
    used = _inspect(sql, len(params))
    allowed = {f"{view}.{column}" for view, fields in catalog.required.items() for column in fields}
    if not used or not used <= allowed:
        raise DataError("invalid_query")
    if used & missing:
        raise DataError("missing_schema")
    return Query(sql=sql, params=tuple(params))
