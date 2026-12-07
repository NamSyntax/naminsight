"""Authentication, authorization, review and result ownership checks."""

import argparse
import asyncio
import os
import subprocess
import sys
import threading
from unittest.mock import AsyncMock

import pytest

from naminsight.access import AccessPolicy, Account, Accounts, SignIn
from naminsight.application.runs import Scope
from naminsight.application.service import open_service
from naminsight.config import Settings
from naminsight.domain import DataError, Intent, Plan
from naminsight.presentation.cli import run_cli

ANALYST = Scope(actor="first", thread="same")
VIEWER = Scope(actor="second", thread="same")
POLICY = AccessPolicy({"first": "analyst", "second": "viewer"})


@pytest.fixture(scope="module")
def directory():
    return Accounts(
        users=(
            Account.create("alice", "analyst", "a unique test passphrase"),
            Account.create("bob", "viewer", "a unique test passphrase"),
        )
    )


async def test_login_uses_independent_salts_and_limits_admission(tmp_path, directory, monkeypatch):
    target = tmp_path / "accounts.json"
    directory.save(target)
    assert "a unique test passphrase" not in target.read_text()
    with pytest.raises(FileExistsError):
        directory.save(target)
    loaded = Accounts.load(str(target))
    first, second = loaded.users
    assert first.digest != second.digest and first.salt != second.salt
    assert first.digest not in repr(first)
    signin = SignIn(loaded)
    assert await signin.authenticate("alice", "a unique test passphrase") == first
    assert await signin.authenticate("alice", "invalid") is None
    assert await signin.authenticate("unknown", "a unique test passphrase") is None
    assert loaded.policy.role(second.actor) == "viewer"
    monkeypatch.setattr("naminsight.access._derive", lambda *_: first.digest)
    for _ in range(17):
        assert await signin.authenticate("alice", "irrelevant") == first
    assert await signin.authenticate("alice", "irrelevant") is None
    if os.name == "posix":
        target.chmod(0o640)
        with pytest.raises(DataError, match="invalid_accounts"):
            Accounts.load(str(target))


def test_identity_configuration_is_closed(tmp_path, directory):
    first, second = directory.users
    with pytest.raises(ValueError):
        Accounts(users=(first, first))
    with pytest.raises(ValueError):
        Accounts(users=(first, second.model_copy(update={"actor": first.actor})))
    with pytest.raises(DataError, match="invalid_password_length"):
        Account.create("alice", "viewer", "short")
    with pytest.raises(DataError, match="invalid_accounts"):
        Accounts.load(str(tmp_path / "missing"))
    with pytest.raises(DataError, match="invalid_accounts"):
        AccessPolicy({})


def test_reader_mapping_is_complete_and_isolated(tmp_path, directory):
    first, second = directory.users
    with pytest.raises(DataError, match="invalid_accounts"):
        directory.sources(str(tmp_path), "postgres://global")
    a = tmp_path / "alice.dsn"
    b = tmp_path / "bob.dsn"
    a.write_text("postgresql://reader@db/first")
    a.chmod(0o600)
    with pytest.raises(DataError, match="invalid_accounts"):
        directory.sources(str(tmp_path), "")
    b.write_text("postgresql://viewer@db/second")
    b.chmod(0o600)
    first_roles, second_roles = directory.sources(str(tmp_path), "").values()
    assert first_roles == {first.actor: "analyst"}
    assert second_roles == {second.actor: "viewer"}
    with pytest.raises(DataError, match="authentication_required"):
        AccessPolicy(first_roles).role(second.actor)
    b.write_text("")
    with pytest.raises(DataError, match="invalid_accounts"):
        directory.sources(str(tmp_path), "")


@pytest.mark.parametrize(
    "intent",
    [
        Intent(metric="order_value"),
        Intent(metric="open_tickets"),
        Intent(metric="order_count", tier="Gold"),
        Intent(metric="order_count", group_by="tier"),
        Intent(metric="order_count", open_only=True),
    ],
)
async def test_viewer_restrictions_apply_to_every_planner_result(monkeypatch, intent):
    async with open_service(access=POLICY) as service:
        read = AsyncMock()
        monkeypatch.setattr(service.db, "fetch", read)
        monkeypatch.setattr(
            service.planner, "plan", AsyncMock(return_value=Plan(action="analyze", intent=intent))
        )
        result = await service.ask(VIEWER, "A provider cannot grant access")
        assert result.status == "deny" and result.reason == "role_restricted"
        assert not result.action and not result.evidence and result.plan.intent is None
        read.assert_not_awaited()


async def test_scope_and_export_check_every_account():
    async with open_service(access=POLICY) as service:
        for owner, other in ((VIEWER, ANALYST), (ANALYST, VIEWER)):
            item = await service.ask(owner, "How many completed orders?")
            assert item.action
            with pytest.raises(DataError, match="not_found"):
                await service.decide(other, item.run_id, item.action.fingerprint, "approve")
            result = await service.decide(owner, item.run_id, item.action.fingerprint, "approve")
            assert result.evidence and result.evidence.result.rows == ((3,),)
            assert service.can_export(owner, result) == (owner == ANALYST)
            assert not service.can_export(other, result)
            with pytest.raises(DataError, match="not_found"):
                await service.get(other, item.run_id)
        with pytest.raises(DataError, match="authentication_required"):
            await service.ask(Scope(actor="unknown", thread="same"), "How many orders?")


async def test_role_reduction_invalidates_pending_approval_and_old_snapshots(tmp_path):
    cfg = Settings(state=str(tmp_path / "state.sqlite"))
    async with open_service(cfg, access=POLICY) as service:
        count = await service.ask(ANALYST, "Count orders")
        assert count.action
        await service.decide(ANALYST, count.run_id, count.action.fingerprint, "approve")
        item = await service.ask(ANALYST, "Total order value")
        assert item.action
    async with open_service(cfg, access=AccessPolicy({"first": "viewer"})) as service:
        assert not await service.history(ANALYST)
        with pytest.raises(DataError, match="role_restricted"):
            await service.decide(ANALYST, item.run_id, item.action.fingerprint, "approve")
        with pytest.raises(DataError, match="policy_changed"):
            await service.get(ANALYST, count.run_id)


@pytest.mark.parametrize("key", ["NAMINSIGHT_USERS_FILE", "NAMINSIGHT_READERS_DIR"])
async def test_cli_cannot_bypass_web_auth(monkeypatch, key):
    monkeypatch.setenv(key, "")
    monkeypatch.setenv("NAMINSIGHT_DSN_FILE", "unreadable")
    with pytest.raises(DataError, match="web_login_required"):
        await run_cli(argparse.Namespace(thread="default", command="history"))
    assert await run_cli(argparse.Namespace(thread="default", command="demo")) == 0


def test_bad_auth_config_fails_before_http_listener(tmp_path):
    path = tmp_path / "identities.json"
    path.write_text('{"private":"private-data-in-config"}')
    path.chmod(0o600)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NAMINSIGHT_", "CHAINLIT_"))}
    env.update(CHAINLIT_APP_ROOT=str(tmp_path), NAMINSIGHT_USERS_FILE=str(path))
    proc = subprocess.run(
        [sys.executable, "-c", "import app"], capture_output=True, text=True, env=env, timeout=20
    )
    assert proc.returncode != 0 and "NAMINSIGHT_USERS_FILE" in proc.stderr
    assert "private-data-in-config" not in proc.stdout + proc.stderr


@pytest.mark.parametrize("root", ["working", "configured"])
def test_credentials_excluded_from_both_public_roots(monkeypatch, tmp_path, directory, root):
    monkeypatch.chdir(tmp_path)
    app = tmp_path / "application"
    monkeypatch.setenv("CHAINLIT_APP_ROOT", str(app))
    public = (tmp_path if root == "working" else app) / "public"
    public.mkdir(parents=True)
    path = public / "accounts.json"
    with pytest.raises(DataError, match="invalid_accounts"):
        directory.save(path)
    assert not path.exists()
    path.write_text(directory.model_dump_json())
    path.chmod(0o600)
    with pytest.raises(DataError, match="invalid_accounts"):
        Accounts.load(str(path))
    for name in ("alice", "bob"):
        target = public / (name + ".dsn")
        target.write_text("postgresql://reader@db/first")
        target.chmod(0o600)
    with pytest.raises(DataError, match="invalid_accounts"):
        directory.sources(str(public), "")


@pytest.mark.parametrize(
    "uri",
    [
        "postgresql://",
        "postgres://reader@db",
        "postgresql://db/analytics",
        "postgresql://reader@/analytics",
        "postgresql://reader@db/",
        "postgresql://reader@/analytics?host=",
        "postgresql://reader@db/%20",
        "postgresql://reader@db/analytics?user=other",
        "postgresql://reader@db/analytics?dbname=other",
    ],
)
def test_reader_dsn_requires_explicit_target(tmp_path, directory, uri):
    for name in ("alice", "bob"):
        path = tmp_path / (name + ".dsn")
        path.write_text(uri)
        path.chmod(0o600)
    with pytest.raises(DataError, match="invalid_accounts"):
        directory.sources(str(tmp_path), "")


def test_reader_dsn_supports_explicit_socket(tmp_path, directory):
    uri = "postgresql://reader@/analytics?host=/tmp/demo/socket"
    for name in ("alice", "bob"):
        path = tmp_path / (name + ".dsn")
        path.write_text(uri)
        path.chmod(0o600)
    assert list(directory.sources(str(tmp_path), "")) == [uri]


async def test_cancelling_sign_in_does_not_release_running_workers(directory, monkeypatch):
    gate = threading.Event()
    started = [threading.Event() for _ in range(3)]

    def block(value, salt):
        started[int(value)].set()
        assert gate.wait(5)
        return "wrong"

    monkeypatch.setattr("naminsight.access._derive", block)
    signin = SignIn(directory)

    async def attempt(i):
        return await signin.authenticate("alice", str(i))

    first, second = [asyncio.create_task(attempt(i)) for i in range(2)]
    try:
        for event in started[:2]:
            assert await asyncio.to_thread(event.wait, 2)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        third = asyncio.create_task(attempt(2))
        assert not await asyncio.to_thread(started[2].wait, 0.15)
    finally:
        gate.set()
    assert await second is None and await third is None and started[2].is_set()
