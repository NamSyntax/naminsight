"""Run live sign-in and account isolation checks with throwaway local identities."""

import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".venv/bin"


@contextmanager
def server(credentials: dict[str, str]):
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        for name in ("app.py", "chainlit.md"):
            shutil.copy(ROOT / name, temp)
        shutil.copytree(ROOT / "public", temp / "public")
        (temp / ".chainlit").mkdir()
        config = (ROOT / ".chainlit/config.toml").read_text().replace(":8000", f":{port}")
        (temp / ".chainlit/config.toml").write_text(config)
        env = {
            k: v for k, v in os.environ.items() if not k.startswith(("NAMINSIGHT_", "CHAINLIT_"))
        }
        env.update(CHAINLIT_NO_TELEMETRY="true", NAMINSIGHT_USERS_FILE=str(temp / "users.json"))
        if db := os.getenv("NAMINSIGHT_TEST_DSN"):
            if not re.fullmatch(
                r"postgresql://naminsight_reader@/naminsight_demo\?host=/tmp/naminsight-pg\.[a-zA-Z0-9]{10}/socket",
                db,
            ):
                raise ValueError("Use scripts/postgres_test.sh for the disposable database")
            subprocess.run(
                [BIN / "python", ROOT / "tests/test_access_sources.py"],
                cwd=temp,
                check=True,
                env={**env, "NAMINSIGHT_TEST_ADMIN_DSN": os.environ["NAMINSIGHT_TEST_ADMIN_DSN"]},
            )
            env["NAMINSIGHT_READERS_DIR"] = str(temp)
        subprocess.run(
            [
                BIN / "python",
                "-c",
                """
import json,sys
from pathlib import Path
from naminsight.access import Account,Accounts
users=tuple(Account.create(role+"@example.test",role,secret) for role,secret in json.load(sys.stdin).items())
Accounts(users=users).save(Path("users.json"))
""",
            ],
            input=json.dumps(credentials),
            text=True,
            cwd=temp,
            env=env,
            check=True,
        )
        app = subprocess.Popen(
            [BIN / "chainlit", "run", "app.py", "-h", "--host", "127.0.0.1", "--port", str(port)],
            cwd=temp,
            env=env,
        )
        try:
            for _ in range(120):
                if app.poll() is not None:
                    raise RuntimeError("The authenticated demo could not start")
                try:
                    with urlopen(url, timeout=1):
                        break
                except URLError:
                    time.sleep(0.25)
            else:
                raise TimeoutError("The demo did not become ready")
            yield url
        finally:
            app.terminate()
            try:
                app.wait(timeout=10)
            except subprocess.TimeoutExpired:
                app.kill()
                app.wait()


def login(page: Page, url: str, role: str, password: str):
    page.goto(url)
    page.locator("input[type=password]").wait_for(timeout=10000)
    page.locator("input:not([type=password]):visible").first.fill(role + "@example.test")
    page.locator("input[type=password]").fill(password)
    page.locator("input[type=password]").press("Enter")
    expect(page.locator("#starters button")).to_have_count(
        2 if role == "viewer" else 4, timeout=10000
    )


def smoke():
    credentials = {role: secrets.token_urlsafe(24) for role in ("analyst", "viewer")}
    with server(credentials) as url, sync_playwright() as pw:
        browser = pw.chromium.launch()
        analyst = browser.new_page()
        viewer = browser.new_page()
        guest = browser.new_page()
        login(analyst, url, "analyst", credentials["analyst"])
        login(viewer, url, "viewer", credentials["viewer"])
        analyst.get_by_text("Tổng giá trị đơn hàng", exact=True).click()
        analyst.get_by_text("Duyệt truy vấn", exact=True).click()
        expect(analyst.get_by_text("300 đơn vị mẫu", exact=True)).to_be_visible()
        link = analyst.locator("a[href*='/project/file/']").first
        expect(link).to_be_visible()
        address = link.evaluate("a => a.href")
        assert analyst.request.get(address).status == 200
        assert viewer.request.get(address).status == 401
        assert guest.request.get(address).status == 401
        viewer.get_by_text("Orders by status", exact=True).click()
        viewer.get_by_text("Approve query", exact=True).click()
        expect(viewer.locator("table tbody tr")).to_have_count(2)
        expected = "9" if os.getenv("NAMINSIGHT_TEST_DSN") else "3"
        expect(viewer.locator("table tbody tr").last.locator("td").last).to_have_text(expected)
        expect(viewer.get_by_text("csv", exact=True)).to_have_count(0)
        viewer.locator("#chat-input").fill("What is the total value of all completed orders?")
        viewer.locator("#chat-input").press("Enter")
        expect(
            viewer.get_by_text("Viewers can count orders by date and status only.", exact=True)
        ).to_be_visible()
        expect(viewer.get_by_text("Approve query", exact=True)).to_have_count(0)
        viewer.locator("#chat-input").fill("/history")
        viewer.locator("#chat-input").press("Enter")
        expect(viewer.get_by_text(re.compile("^View [a-f0-9]{12}$"))).to_have_count(1)
        expect(viewer.get_by_text("300 đơn vị mẫu", exact=True)).to_have_count(0)
        assert analyst.request.post(url + "/logout").ok
        assert analyst.request.get(address).status == 401
        browser.close()


if __name__ == "__main__":
    smoke()
