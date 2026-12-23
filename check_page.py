"""Check that the web page gives the same score as Python on every test message.
Needs: pip install playwright, and Google Chrome."""
import json
import os
from playwright.sync_api import sync_playwright

rows = json.load(open("data/python_scores.json", encoding="utf-8"))
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
    page = browser.new_page()
    page.goto("file://" + os.path.abspath("index.html"))
    web = page.evaluate("texts => texts.map(t => check(t).score)", [r["text"] for r in rows])
    browser.close()
worst = max(abs(a - r["score"]) for a, r in zip(web, rows))
print(f"{len(rows)} messages compared, biggest difference {worst:.4f}")
assert worst < 0.01
