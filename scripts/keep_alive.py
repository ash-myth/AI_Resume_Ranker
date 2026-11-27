"""Keep a hosted Streamlit Community Cloud app awake via headless Chromium.

Streamlit Community Cloud hibernates free apps after ~12 hours without real
browser traffic and serves a sleep overlay behind JavaScript/iframes. Plain
HTTP GET checks do not execute JS or open Streamlit's WebSocket session, so
this script loads the app in Playwright, clicks the wake-up button if asleep,
waits for the live app container, and briefly holds the WebSocket open.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

DEFAULT_APP_URL = "https://resume-ranker-ashmitchatterjee.streamlit.app/"

WAKE_BUTTON_SELECTORS: tuple[str, ...] = (
    "button:has-text('get this app back up')",
    "button:has-text('Wake up')",
    "[data-testid='wakeup-button']",
)

APP_READY_SELECTORS: tuple[str, ...] = (
    "button:has-text('Run Extraction & Hybrid Ranking')",
    "text=Pipeline Configuration",
    "text=ResumeIQ",
)

ERROR_SELECTORS: tuple[str, ...] = (
    "[data-testid='stException']",
    "text=Error running app",
    "text=Oh no.",
)


def resolve_target_url(cli_url: str | None = None) -> str:
    """Resolve target Streamlit URL from CLI flag, env var, or project default."""
    candidate = (cli_url or os.environ.get("STREAMLIT_APP_URL") or "").strip()
    return candidate or DEFAULT_APP_URL


def _iter_contexts(page: Any) -> Iterable[Any]:
    """Yield the page and any attached child frames without duplicates."""
    seen: set[int] = set()
    candidates = [page, *(getattr(page, "frames", None) or ())]
    for ctx in candidates:
        if ctx is None or id(ctx) in seen:
            continue
        seen.add(id(ctx))
        yield ctx


def find_first_visible(page: Any, selectors: tuple[str, ...]) -> Any | None:
    """Return the first currently visible locator across page and child frames."""
    for ctx in _iter_contexts(page):
        for selector in selectors:
            try:
                locator = ctx.locator(selector).first
                if locator.is_visible():
                    return locator
            except Exception:
                continue
    return None


def _wait_for_app_ready(
    page: Any,
    *,
    timeout_s: float,
    poll_interval_s: float,
    monotonic_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
) -> bool:
    """Poll until the live Streamlit container renders or an error appears."""
    deadline = monotonic_fn() + timeout_s
    while monotonic_fn() < deadline:
        if find_first_visible(page, ERROR_SELECTORS) is not None:
            raise RuntimeError("Streamlit app rendered an error banner while booting.")
        if find_first_visible(page, APP_READY_SELECTORS) is not None:
            return True
        sleep_fn(poll_interval_s)
    return find_first_visible(page, APP_READY_SELECTORS) is not None


def _capture_failure_screenshot(page: Any, screenshot_path: str | None) -> None:
    """Save a diagnostic screenshot without masking the original exception."""
    if not screenshot_path:
        return
    try:
        Path(screenshot_path).parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=screenshot_path, full_page=True)
        print(f"[KEEPALIVE] Saved diagnostic screenshot -> {screenshot_path}", flush=True)
    except Exception as exc:
        print(f"[KEEPALIVE] Could not save screenshot: {exc}", flush=True)


def run_keepalive_session(
    page: Any,
    url: str,
    *,
    initial_wait_ms: int = 15_000,
    wake_timeout_ms: int = 90_000,
    hold_seconds: float = 10.0,
    poll_interval_s: float = 0.5,
    screenshot_path: str | None = "keepalive_failure.png",
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Visit `url`, wake the app if hibernating, and confirm live UI rendering."""
    try:
        print(f"[KEEPALIVE] Navigating to {url}", flush=True)
        # Never use wait_until="networkidle": Streamlit keeps an open WebSocket that never idles.
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)

        deadline = monotonic_fn() + (initial_wait_ms / 1000.0)
        status: str | None = None

        while monotonic_fn() < deadline:
            if find_first_visible(page, ERROR_SELECTORS) is not None:
                raise RuntimeError("Streamlit app rendered an error banner.")

            wake_btn = find_first_visible(page, WAKE_BUTTON_SELECTORS)
            if wake_btn is not None:
                print("[KEEPALIVE] App is sleeping; clicking wake-up button...", flush=True)
                wake_btn.click()
                ready = _wait_for_app_ready(
                    page,
                    timeout_s=wake_timeout_ms / 1000.0,
                    poll_interval_s=poll_interval_s,
                    monotonic_fn=monotonic_fn,
                    sleep_fn=sleep_fn,
                )
                if not ready:
                    raise TimeoutError(
                        f"Timed out after {wake_timeout_ms} ms waiting for app to wake."
                    )
                status = "woken"
                break

            if find_first_visible(page, APP_READY_SELECTORS) is not None:
                status = "already_awake"
                break

            sleep_fn(poll_interval_s)

        if status is None:
            raise TimeoutError(
                f"Neither live app UI nor wake-up screen detected within {initial_wait_ms} ms."
            )

        if hold_seconds > 0:
            print(
                f"[KEEPALIVE] Status={status}. Holding WebSocket session open for {hold_seconds:.1f}s...",
                flush=True,
            )
            sleep_fn(hold_seconds)

        print(f"[KEEPALIVE] Success: app is live (status={status}).", flush=True)
        return status
    except Exception:
        _capture_failure_screenshot(page, screenshot_path)
        raise


def wake_streamlit_app(
    url: str,
    *,
    initial_wait_ms: int = 15_000,
    wake_timeout_ms: int = 90_000,
    hold_seconds: float = 10.0,
    screenshot_path: str | None = "keepalive_failure.png",
) -> str:
    """Launch headless Chromium, run a keep-alive check, and return the app state."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        try:
            return run_keepalive_session(
                page,
                url,
                initial_wait_ms=initial_wait_ms,
                wake_timeout_ms=wake_timeout_ms,
                hold_seconds=hold_seconds,
                screenshot_path=screenshot_path,
            )
        finally:
            context.close()
            browser.close()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keep Streamlit Community Cloud app awake.")
    parser.add_argument("--url", default=None, help="Target Streamlit app URL")
    parser.add_argument(
        "--initial-wait-ms",
        type=int,
        default=15_000,
        help="Time to wait for initial app or sleep UI (default: 15000 ms)",
    )
    parser.add_argument(
        "--wake-timeout-ms",
        type=int,
        default=90_000,
        help="Time to wait after clicking wake-up button (default: 90000 ms)",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=10.0,
        help="Seconds to keep the active WebSocket session open (default: 10.0)",
    )
    parser.add_argument(
        "--screenshot",
        default="keepalive_failure.png",
        help="Diagnostic screenshot output path on failure",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    target_url = resolve_target_url(args.url)
    try:
        wake_streamlit_app(
            target_url,
            initial_wait_ms=args.initial_wait_ms,
            wake_timeout_ms=args.wake_timeout_ms,
            hold_seconds=args.hold_seconds,
            screenshot_path=args.screenshot,
        )
        return 0
    except Exception as exc:
        print(f"[KEEPALIVE] Failed for {target_url}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
