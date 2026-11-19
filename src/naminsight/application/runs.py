"""Server-owned run records. No question text, raw rows or model messages are persisted."""

import hashlib
import json
from decimal import Decimal
from typing import Literal
from uuid import uuid4

from pydantic import Field

from naminsight.domain import Contract, Plan, Query, Result

type Status = Literal[
    "pending",
    "running",
    "succeeded",
    "clarify",
    "insufficient_data",
    "deny",
    "greet",
    "rejected",
    "expired",
    "failed",
    "cancelled",
    "unknown",
]


def new_id() -> str:
    return uuid4().hex


class Scope(Contract):
    actor: str = Field(min_length=1, max_length=128)
    thread: str = Field(min_length=1, max_length=128)


class Action(Contract):
    """Complete approval scope. A decision is bound to this immutable snapshot."""

    scope: Scope
    run_id: str
    query: Query
    plan: Plan
    source: str
    catalog: str
    policy: str
    expires_at: float
    max_attempts: int = 2

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


class Evidence(Contract):
    result_id: str
    source_run: str
    query: Query
    read_at: float
    result: Result


class Run(Contract):
    run_id: str
    scope: Scope
    created_at: float
    keep_until: float
    plan: Plan
    status: Status
    source: str
    catalog: str
    policy: str
    action: Action | None = None
    evidence: Evidence | None = None
    decision_at: float | None = None
    reason: str = ""
    attempts: int = 0
    timings: dict[str, float] = Field(default_factory=dict)

    @property
    def processing_ms(self) -> float:
        return self.timings.get("planning_ms", 0) + self.timings.get("execution_ms", 0)

    def dump(self) -> str:
        # Distinguish decimals from text in tables, including after a restart.
        def encode(value):
            if isinstance(value, Decimal):
                return {"decimal": str(value)}
            return value.isoformat()

        return json.dumps(self.model_dump(), default=encode, separators=(",", ":"))

    @classmethod
    def load(cls, raw: str) -> "Run":
        def hook(obj):
            if set(obj) == {"decimal"}:
                return Decimal(obj["decimal"])
            return obj

        return cls.model_validate(json.loads(raw, object_hook=hook))
