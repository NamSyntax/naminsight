"""Deployment settings. Environment variables are the sole source."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from naminsight.domain import DataError


def _secret(name: str) -> str:
    value = os.getenv(name, "")
    path = os.getenv(name + "_FILE")
    if path:
        if value:
            raise DataError("invalid_config")
        try:
            value = Path(path).read_text().strip()
        except (OSError, UnicodeError):
            raise DataError("invalid_config") from None
        if not value:
            raise DataError("invalid_config")
    return value


@dataclass(frozen=True)
class Settings:
    state: str = ":memory:"
    dsn: str = field(default="", repr=False)
    mode: str = "demo"
    model: str = ""
    base_url: str = field(default="", repr=False)
    api_key: str = field(default="", repr=False)
    model_ca_file: str = field(default="", repr=False)
    timezone: str = "Asia/Ho_Chi_Minh"
    approval_seconds: int = 300
    retention_seconds: int = 86400
    processing_seconds: float = 30
    concurrency: int = 8

    def __post_init__(self) -> None:
        if self.mode not in ("demo", "local", "cloud") or not self.state.strip():
            raise DataError("invalid_config")
        if self.dsn and not self.dsn.startswith(("postgresql://", "postgres://")):
            raise DataError("invalid_config")
        if not 0 < self.approval_seconds < self.retention_seconds or self.concurrency < 1:
            raise DataError("invalid_config")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError):
            raise DataError("invalid_config") from None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            state=os.getenv("NAMINSIGHT_STATE", ".naminsight/runs.sqlite"),
            dsn=_secret("NAMINSIGHT_DSN"),
            mode=os.getenv("NAMINSIGHT_MODE", "demo"),
            model=os.getenv("NAMINSIGHT_MODEL", ""),
            base_url=os.getenv("NAMINSIGHT_BASE_URL", ""),
            api_key=_secret("NAMINSIGHT_API_KEY"),
            model_ca_file=os.getenv("NAMINSIGHT_MODEL_CA_FILE", ""),
            timezone=os.getenv("NAMINSIGHT_TIMEZONE", "Asia/Ho_Chi_Minh"),
        )
