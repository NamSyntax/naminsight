"""Versioned physical mappings and the finite set of supported business measures."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from naminsight.domain import Contract, Metric


@dataclass(frozen=True)
class Measure:
    source: Literal["orders", "support_tickets"]
    unit: str
    numerator: Literal["n", "total", "buyers", "resolved"]
    denominator: Literal["n", "buyers"] | None = None


# Expressions are registered in code so configuration cannot introduce new operations.
MEASURES: dict[Metric, Measure] = {
    "order_count": Measure("orders", "orders", "n"),
    "order_value": Measure("orders", "demo_units", "total"),
    "avg_order_value": Measure("orders", "demo_units", "total", "n"),
    "avg_customer_value": Measure("orders", "demo_units", "total", "buyers"),
    "buyer_count": Measure("orders", "customers", "buyers"),
    "open_tickets": Measure("support_tickets", "tickets", "n"),
    "resolution_rate": Measure("support_tickets", "percent", "resolved", "n"),
}

SCHEMA = {
    "orders": {
        "id": "int4",
        "customer_id": "int4",
        "amount": "int4",
        "status": "text",
        "order_date": "date",
    },
    "customers": {"id": "int4", "tier": "text"},
    "support_tickets": {"id": "int4", "customer_id": "int4", "resolved": "bool"},
}

type Identifier = Annotated[str, Field(pattern=r"^[a-z_][a-z0-9_]{0,62}$")]
type Label = Annotated[str, Field(min_length=1, max_length=100)]


class View(Contract):
    name: Identifier
    columns: dict[str, Identifier]


class Translation(Contract):
    en: Label
    vi: Label


class Catalog(Contract):
    version: Label
    owner: Label
    views: dict[str, View]
    labels: dict[str, Translation]

    @model_validator(mode="after")
    def validate_mapping(self) -> Self:
        if self.labels.keys() != MEASURES.keys() | {"status", "tier", "month"}:
            raise ValueError("Provide exactly one VI/EN label per metric and dimension")
        if self.views.keys() != SCHEMA.keys() or len({v.name for v in self.views.values()}) != len(
            SCHEMA
        ):
            raise ValueError("Each analytical entity needs a distinct view")
        for entity, types in SCHEMA.items():
            fields = self.views[entity].columns
            if fields.keys() != types.keys() or len(set(fields.values())) != len(types):
                raise ValueError(f"Expected a one-to-one field mapping for {entity}")
        return self

    @property
    def required(self) -> dict[str, dict[str, str]]:
        """PostgreSQL udt_name by physical view and column."""
        return {
            view.name: {column: SCHEMA[entity][key] for key, column in view.columns.items()}
            for entity, view in self.views.items()
        }

    def label(self, metric: str, lang: str) -> str:
        pair = self.labels[metric]
        return pair.vi if lang == "vi" else pair.en


def load_catalog(path: Path | None = None) -> Catalog:
    if path is None:
        bundled = Path(__file__).with_name("demo.toml")
        path = (
            bundled
            if bundled.exists()
            else Path(__file__).resolve().parents[3] / "catalog" / "demo.toml"
        )
    with path.open("rb") as data:
        return Catalog.model_validate(tomllib.load(data))
