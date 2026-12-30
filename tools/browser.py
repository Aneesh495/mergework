"""Exercise the loopback inspector in a real Chromium browser."""
from pathlib import Path
import os
from threading import Thread

from playwright.sync_api import sync_playwright, expect

from mergework.server import server
from mergework.vocab import Vocab


def check(old, new, text, output):
    with server(old, new, 0) as http, sync_playwright() as pw:
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            chrome = os.environ.get("MERGEWORK_CHROME")
            if not chrome and Path("/Applications/Google Chrome.app").exists():
                chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            browser = pw.chromium.launch(executable_path=chrome)
            page = browser.new_page(viewport=dict(width=1180, height=960))
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            page.locator("#input").fill(text)
            page.get_by_role("button", name="Compare").click()
            expect(page.locator("#status")).to_have_text("Re-encode required")
            page.locator(".changed").first.click()
            expect(page.locator("#detail")).to_contain_text("graphemes")
            page.screenshot(path=output, full_page=True)
            page.set_viewport_size(dict(width=375, height=800))
            page.locator("#kind").select_option("hex")
            page.locator("#input").fill("ff")
            page.get_by_role("button", name="Compare").click()
            expect(page.locator("#status")).to_have_text("Cache valid")
            expect(page.locator(".token").first).to_contain_text("0xff")
            if page.evaluate("document.documentElement.scrollWidth") > 375:
                raise ValueError("mobile overflow")
            page.locator("#input").fill("ffz")
            page.get_by_role("button", name="Compare").click()
            expect(page.locator("#status")).to_have_text("invalid hex")
            version = browser.version
            browser.close()
            return version
        finally:
            http.shutdown()
            thread.join()


if __name__ == "__main__":
    old, new = [Vocab.unpack(Path(f".local/demo/{v}.mw").read_bytes()) for v in ("old", "new")]
    print(check(old, new, "rain in Spain", ".local/browser.png"))
