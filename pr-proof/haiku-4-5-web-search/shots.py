"""shots.py BASE OUT_DIR LABEL: log in to the Admin UI at BASE with the master key in PROOF_KEY, then save a PNG of the chat
page's Tools popover (where "Deep research" sits) for each model and one of the Model Hub's model table, with the entry
and rows the PR changes outlined in red. Each step's URL, clicks and inputs go to OUT_DIR/steps.jsonl. PROOF_BROWSER
names the Chromium binary."""

import json
import os
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE, OUT, LABEL = sys.argv[1].rstrip("/"), Path(sys.argv[2]), sys.argv[3]
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ("claude-haiku-4-5", "azure_ai/claude-haiku-4-5", "bedrock/claude_platform/claude-haiku-4-5")
OUTLINE = "el => { el.style.outline = '3px solid red'; el.style.outlineOffset = '2px'; }"
CELL_BOX = "el => { el.style.boxShadow = 'inset 0 0 0 3px red'; }"
steps = (OUT / "steps.jsonl").open("a")


def note(**fields):
    steps.write(json.dumps(fields) + "\n")
    steps.flush()
    print(json.dumps(fields))


def slug(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name)


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=os.environ["PROOF_BROWSER"])
    page = browser.new_page(viewport={"width": 1440, "height": 900})

    page.goto(f"{BASE}/ui/login/")
    page.locator('input[autocomplete="username"]').fill("admin")
    page.locator('input[autocomplete="current-password"]').fill(os.environ["PROOF_KEY"])
    page.locator('button[type="submit"]').click()
    page.wait_for_url(lambda url: "/login" not in url, timeout=120_000)
    note(step="login", url=f"{BASE}/ui/login/", inputs={"Username": "admin", "Password": "<master key>"},
         clicks=["Login"], landed=page.url.replace(BASE, ""))

    for model in MODELS:
        page.goto(f"{BASE}/ui/chat/")
        picker = page.locator("button.moyai-chat-model-picker")
        picker.wait_for(timeout=120_000)
        picker.click()
        page.get_by_label("Search models").fill(model)
        option = page.locator("button").filter(
            has=page.locator("span.block.truncate.text-sm", has_text=re.compile(rf"^{re.escape(model)}$"))
        )
        option.first.click()
        page.get_by_role("button", name="Connect tools").click()
        research = page.get_by_role("button", name="Deep research")
        research.wait_for(timeout=30_000)
        page.wait_for_timeout(500)
        enabled = research.is_enabled()
        reason = research.locator("xpath=following-sibling::p").all_inner_texts()
        research.locator("xpath=..").evaluate(OUTLINE)
        path = OUT / f"{LABEL}-chat-{slug(model)}.png"
        page.screenshot(path=path)
        note(step="chat", url=f"{BASE}/ui/chat/", clicks=["model picker", model, "Tools (+)"],
             inputs={"Search models": model}, deep_research_enabled=enabled, reason=reason,
             picked=picker.inner_text().strip(), boxed="Deep research entry", png=path.name)

    page.goto(f"{BASE}/ui/model-hub-table/")
    row_locators = {
        model: page.locator("tr").filter(has=page.get_by_text(model, exact=True)).first for model in MODELS
    }
    try:
        for row in row_locators.values():
            row.wait_for(state="attached", timeout=180_000)
        search = page.get_by_placeholder(re.compile("Search model names"))
        search.fill("claude-haiku-4-5")
        for row in row_locators.values():
            row.wait_for(state="attached", timeout=60_000)
    except Exception:
        page.screenshot(path=OUT / f"{LABEL}-model-hub-debug.png", full_page=True)
        (OUT / f"{LABEL}-model-hub-debug.txt").write_text(page.inner_text("body"))
        raise
    page.wait_for_timeout(1500)
    rows = {model: row.inner_text().replace("\n", " | ") for model, row in row_locators.items()}
    page.locator("table").filter(has=page.get_by_text(MODELS[0], exact=True)).first.scroll_into_view_if_needed()
    for row in row_locators.values():
        row.locator("td").filter(has_text="Vision").first.evaluate(CELL_BOX)
    path = OUT / f"{LABEL}-model-hub.png"
    page.screenshot(path=path)
    note(step="model hub", url=f"{BASE}/ui/model-hub-table/", clicks=["Model Hub tab (default)"],
         inputs={"Search Models": "claude-haiku-4-5"}, rows=rows, boxed="each row's Features cell", png=path.name)
    browser.close()
