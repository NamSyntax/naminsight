"""Closed vocabulary crossing the model, approval and execution boundaries."""

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

type Metric = Literal[
    "order_count",
    "order_value",
    "avg_order_value",
    "avg_customer_value",
    "buyer_count",
    "open_tickets",
    "resolution_rate",
]
type Language = Literal["vi", "en"]
type Cell = str | int | Decimal | None


class DataError(Exception):
    """A public reason code only. Never forward driver messages or credentials."""

    def __init__(self, code: str, retryable: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.retryable = retryable


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Intent(Contract):
    metric: Metric
    status: Literal["Completed", "Cancelled", "Pending"] | None = None
    tier: Literal["Silver", "Gold", "Platinum"] | None = None
    open_only: bool = False
    group_by: Literal["status", "tier", "month"] | None = None
    start: date | None = None
    end: date | None = None
    compare: bool = False
    chart: Literal["bar", "line"] | None = None


class Plan(Contract):
    action: Literal["analyze", "deny", "insufficient_data", "clarify", "greet", "redraw"]
    intent: Intent | None = None
    reason: str = ""
    lang: Language = "en"
    tokens_in: int = 0
    tokens_out: int = 0
    model_calls: int = 0


class Query(Contract):
    sql: str
    params: tuple[str, ...] = ()


class Result(Contract):
    columns: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]
    checks: tuple[str, ...]
    unit: str
    numerator: Decimal | None = None
    denominator: Decimal | None = None
    decomposition: dict[str, Decimal] | None = None
