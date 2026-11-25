"""Standalone Chromium release smoke, run against the supplied synthetic Compose demo."""

import csv
import os
import re
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

URL = os.getenv("NAMINSIGHT_UI_URL", "http://127.0.0.1:8000")
CAPTURE = os.getenv("NAMINSIGHT_CAPTURE_DIR")


def snapshot(page: Page, name: str) -> None:
    if CAPTURE:
        page.wait_for_timeout(750)
        page.screenshot(path=Path(CAPTURE) / (name + ".png"))


def check_width(page: Page) -> None:
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def smoke():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        desktop = browser.new_page(viewport={"width": 1220, "height": 1080})
        mobile = browser.new_page(viewport={"width": 390, "height": 844})
        errors: list[str] = []
        for page in (desktop, mobile):
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(URL)
            expect(page.locator("#starters button")).to_have_count(4, timeout=15000)
            check_width(page)
        snapshot(desktop, "workspace")
        mobile.get_by_text("Tổng giá trị đơn hàng", exact=True).click()
        expect(mobile.get_by_text(re.compile("SELECT COUNT.*EXISTS"))).to_be_visible()
        check_width(mobile)
        expect(mobile.get_by_text("csv", exact=True)).to_have_count(0)
        mobile.get_by_text("Duyệt truy vấn", exact=True).click()
        expect(mobile.get_by_text("300 đơn vị mẫu", exact=True)).to_be_visible()
        check_width(mobile)
        snapshot(mobile, "mobile")
        with mobile.expect_download() as event:
            mobile.get_by_text("csv", exact=True).click()
        with event.value.path().open(encoding="utf-8-sig") as stream:
            assert list(csv.reader(stream)) == [["order_value"], ["300"]]
        mobile.get_by_text("Cách tính", exact=True).click()
        expect(mobile.get_by_text(re.compile("exists_in_reconciliation"))).to_be_visible()

        desktop.locator("#starter-orders-by-status").focus()
        desktop.keyboard.press("Enter")
        desktop.get_by_text("Approve query", exact=True).click()
        expect(desktop.locator(".js-plotly-plot")).to_be_visible(timeout=15000)
        expect(desktop.locator("table tbody tr")).to_have_count(2)
        expect(desktop.get_by_text("300 đơn vị mẫu", exact=True)).to_have_count(0)
        with desktop.expect_download() as event:
            desktop.get_by_text("csv", exact=True).click()
        with event.value.path().open(encoding="utf-8-sig") as stream:
            assert list(csv.reader(stream)) == [
                ["status", "order_count"],
                ["Cancelled", "1"],
                ["Completed", "3"],
            ]
        snapshot(desktop, "chart")
        desktop.locator("#chat-input").fill("How many completed orders?")
        desktop.locator("#chat-input").press("Enter")
        expect(desktop.get_by_text("Reject", exact=True)).to_be_visible()
        desktop.locator("#chat-input").fill("/review")
        desktop.locator("#chat-input").press("Enter")
        expect(desktop.get_by_text("/review", exact=True)).to_be_visible()
        expect(desktop.get_by_text("Reject", exact=True)).to_have_count(1)
        desktop.get_by_text("Reject", exact=True).click()
        expect(desktop.get_by_text("Rejected. No query was run.", exact=True)).to_be_visible()
        expect(desktop.get_by_text("csv", exact=True)).to_have_count(1)
        desktop.locator("#chat-input").fill("/history")
        desktop.locator("#chat-input").press("Enter")
        snapshots = desktop.get_by_text(re.compile(r"^View [a-f0-9]{12}$"))
        expect(snapshots).to_have_count(1)
        downloads = desktop.get_by_text("csv", exact=True)
        snapshots.click()
        expect(downloads).to_have_count(2)
        expect(desktop.locator(".js-plotly-plot")).to_have_count(2)
        expect(desktop.get_by_text("Approve query", exact=True)).to_have_count(0)
        mobile.locator("#chat-input").fill(
            "So sánh tổng giá trị đơn hoàn tất tháng 1 và tháng 2 năm 2025."
        )
        mobile.locator("#chat-input").press("Enter")
        mobile.get_by_text("Duyệt truy vấn", exact=True).click()
        expect(mobile.get_by_text("+600 đơn vị mẫu", exact=True)).to_be_visible()
        expect(mobile.get_by_text("+225.00", exact=True)).to_be_visible()
        expect(mobile.get_by_text("+375.00", exact=True)).to_be_visible()
        expect(mobile.locator(".js-plotly-plot")).to_be_visible()
        check_width(mobile)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    smoke()
