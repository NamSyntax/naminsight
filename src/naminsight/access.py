"""Optional web identity directory and application-level analytical permissions."""

import argparse
import asyncio
import getpass
import hashlib
import os
import secrets
import stat
import time
from collections import deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import Literal
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

from pydantic import Field, ValidationError, model_validator

from naminsight.domain import Contract, DataError, Intent

type Role = Literal["analyst", "viewer"]


class AccessPolicy:
    """Trusted actor IDs come from the authenticated transport, never client metadata."""

    def __init__(self, roles: Mapping[str, Role]):
        if not roles or any(r not in ("analyst", "viewer") for r in roles.values()):
            raise DataError("invalid_accounts")
        self._roles = MappingProxyType(dict(roles))

    @property
    def version(self) -> str:
        return "roles-v1:" + repr(sorted(self._roles.items()))

    def role(self, actor: str) -> Role:
        if actor not in self._roles:
            raise DataError("authentication_required")
        return self._roles[actor]

    def permits(self, actor: str, intent: Intent) -> bool:
        if self.role(actor) == "analyst":
            return True
        # Restrict even count queries to the orders view. A tier filter or
        # qualification by open tickets would expose other entities.
        return (
            intent.metric == "order_count"
            and intent.group_by in (None, "status", "month")
            and not intent.tier
            and not intent.open_only
            and not intent.compare
        )


def _derive(password: str, salt: str) -> str:
    return hashlib.scrypt(
        password.encode(),
        salt=bytes.fromhex(salt),
        n=2**15,
        r=8,
        p=3,
        maxmem=64 * 1024 * 1024,
        dklen=32,
    ).hex()


class Account(Contract):
    username: str = Field(pattern=r"^[a-z0-9][a-z0-9._@+-]{0,63}$")
    actor: str = Field(pattern=r"^web-[0-9a-f]{32}$")
    role: Role
    salt: str = Field(pattern=r"^[0-9a-f]{32}$", repr=False)
    digest: str = Field(pattern=r"^[0-9a-f]{64}$", repr=False)

    @classmethod
    def create(cls, username: str, role: Role, password: str) -> "Account":
        if not 15 <= len(password) <= 256 or not password.strip():
            raise DataError("invalid_password_length")
        salt = secrets.token_hex(16)
        return cls(
            username=username,
            actor="web-" + uuid4().hex,
            role=role,
            salt=salt,
            digest=_derive(password, salt),
        )


def _check_private_target(path: Path) -> None:
    try:
        target = path.resolve()
        roots = (Path.cwd(), Path(os.getenv("CHAINLIT_APP_ROOT", ".")))
        if any(target.is_relative_to((root / "public").resolve()) for root in roots):
            raise DataError("invalid_accounts")
    except (OSError, ValueError, RuntimeError):
        raise DataError("invalid_accounts") from None


def _reader_dsn(raw: bytes) -> str:
    """Reject incomplete mappings instead of inheriting ambient PostgreSQL defaults."""
    try:
        dsn = raw.decode().strip()
        uri = urlsplit(dsn)
        query = parse_qs(uri.query, keep_blank_values=True)
        socket_hosts = query.get("host", [])
        socket = len(socket_hosts) == 1 and socket_hosts[0].startswith("/")
        database = unquote(uri.path.removeprefix("/")).strip()
        if (
            not dsn.startswith(("postgresql://", "postgres://"))
            or any(c.isspace() or c == "\x00" for c in dsn)
            or not unquote(uri.username or "").strip()
            or not database
            or "/" in database
            or uri.fragment
            or (uri.port is not None and uri.port < 1)
            or (not uri.hostname and not socket)
            or (uri.hostname and socket_hosts)
            or query.keys() & {"user", "database", "dbname"}
        ):
            raise DataError("invalid_accounts")
        return dsn
    except ValueError:
        raise DataError("invalid_accounts") from None


def _private_file(path: Path, limit: int) -> bytes:
    _check_private_target(path)
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise DataError("invalid_accounts")
        if os.name == "posix" and info.st_mode & 0o077:
            raise DataError("invalid_accounts")
        return path.read_bytes()
    except (OSError, ValueError, RuntimeError):
        raise DataError("invalid_accounts") from None


class Accounts(Contract):
    version: Literal["scrypt-32768-8-3-v1"] = "scrypt-32768-8-3-v1"
    users: tuple[Account, ...] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def unique_identities(self):
        if len({a.username for a in self.users}) != len(self.users) or len(
            {a.actor for a in self.users}
        ) != len(self.users):
            raise ValueError("duplicate identity")
        return self

    @classmethod
    def load(cls, path: str) -> "Accounts":
        try:
            return cls.model_validate_json(_private_file(Path(path), 128 * 1024), strict=True)
        except ValueError:
            raise DataError("invalid_accounts") from None

    def sources(self, directory: str | None, default_dsn: str) -> dict[str, dict[str, Role]]:
        """One role directory per distinct source. Never fall back on partial mappings."""
        if directory is not None and (not directory.strip() or default_dsn):
            raise DataError("invalid_accounts")
        groups: dict[str, dict[str, Role]] = {}
        for account in self.users:
            dsn = default_dsn
            if directory is not None:
                raw = _private_file(Path(directory) / (account.username + ".dsn"), 8192)
                dsn = _reader_dsn(raw)
            groups.setdefault(dsn, {})[account.actor] = account.role
            if len(groups) > 8:
                raise DataError("too_many_sources")
        return groups

    def save(self, path: Path) -> None:
        _check_private_target(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Never replace an existing login directory or silently follow a symlink.
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(self.model_dump_json(indent=2) + "\n")

    @property
    def policy(self) -> AccessPolicy:
        return AccessPolicy({a.actor: a.role for a in self.users})


class SignIn:
    """Bound CPU and memory spent on password verification in one app process."""

    def __init__(self, directory: Accounts):
        self._users = {a.username: a for a in directory.users}
        self._dummy = directory.users[0]
        # Cancelling an HTTP handler cannot interrupt a running scrypt call.
        # Count actual worker threads, not the lifetime of the awaiting coroutine.
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="naminsight-login")
        self._attempts: deque[float] = deque()

    async def authenticate(self, username: str, password: str) -> Account | None:
        now = time.monotonic()
        while self._attempts and self._attempts[0] <= now - 60:
            self._attempts.popleft()
        if len(self._attempts) >= 20 or len(username) > 64 or len(password) > 256:
            return None
        self._attempts.append(now)
        account = self._users.get(username)
        record = account or self._dummy
        digest = await asyncio.get_running_loop().run_in_executor(
            self._workers, _derive, password, record.salt
        )
        return account if secrets.compare_digest(record.digest, digest) else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a private NamInsight web account file.")
    parser.add_argument("file", type=Path)
    parser.add_argument("users", nargs="+", metavar="username:role")
    args = parser.parse_args()
    users = []
    try:
        for item in args.users:
            name, _, role = item.partition(":")
            if role not in ("analyst", "viewer"):
                parser.error("Roles must be analyst or viewer.")
            value = getpass.getpass(f"New password for {name} (15–256 characters) ")
            if value != getpass.getpass("Confirm password "):
                parser.error("Passwords do not match.")
            users.append(Account.create(name, role, value))
        Accounts(users=tuple(users)).save(args.file)
    except FileExistsError:
        parser.error("File exists. Create a new file to rotate accounts.")
    except (DataError, ValidationError, OSError):
        parser.error(
            "Cannot create accounts. Check usernames, duplicate users, password lengths and file permissions."
        )
    print(f"Created {len(users)} accounts. Set NAMINSIGHT_USERS_FILE to the private file path.")


if __name__ == "__main__":
    main()
