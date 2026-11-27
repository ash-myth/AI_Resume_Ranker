from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "keep_alive.py"
_SPEC = importlib.util.spec_from_file_location("keep_alive", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
keep_alive = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(keep_alive)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _FakeLocator:
    def __init__(self, visible: bool = False, on_click=None) -> None:
        self._visible = visible
        self._on_click = on_click
        self.clicked = False

    @property
    def first(self) -> _FakeLocator:
        return self

    def is_visible(self) -> bool:
        return self._visible

    def click(self) -> None:
        self.clicked = True
        if self._on_click is not None:
            self._on_click()


class _FakeContext:
    def __init__(self, visible_selectors: set[str] | None = None, on_click_map=None) -> None:
        self.visible_selectors = visible_selectors if visible_selectors is not None else set()
        self.on_click_map = on_click_map or {}

    def locator(self, selector: str) -> _FakeLocator:
        return _FakeLocator(
            visible=selector in self.visible_selectors,
            on_click=self.on_click_map.get(selector),
        )


class _FakePage(_FakeContext):
    def __init__(self, visible_selectors: set[str] | None = None, frames=None) -> None:
        super().__init__(visible_selectors=visible_selectors)
        self.frames = frames or []
        self.goto_calls: list[tuple[str, str]] = []
        self.screenshots: list[str] = []

    def goto(self, url: str, wait_until: str = "load", timeout: int = 30_000) -> None:
        self.goto_calls.append((url, wait_until))

    def screenshot(self, path: str, full_page: bool = True) -> None:
        self.screenshots.append(path)


def test_resolve_target_url_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STREAMLIT_APP_URL", raising=False)
    assert keep_alive.resolve_target_url() == keep_alive.DEFAULT_APP_URL

    monkeypatch.setenv("STREAMLIT_APP_URL", "https://custom.streamlit.app/")
    assert keep_alive.resolve_target_url() == "https://custom.streamlit.app/"
    assert keep_alive.resolve_target_url("https://override.streamlit.app/") == (
        "https://override.streamlit.app/"
    )


def test_keepalive_already_awake_uses_domcontentloaded() -> None:
    clock = _FakeClock()
    page = _FakePage(visible_selectors={"button:has-text('Run Extraction & Hybrid Ranking')"})

    status = keep_alive.run_keepalive_session(
        page,
        "https://example.streamlit.app/",
        hold_seconds=8.0,
        screenshot_path=None,
        monotonic_fn=clock.monotonic,
        sleep_fn=clock.sleep,
    )

    assert status == "already_awake"
    assert page.goto_calls == [("https://example.streamlit.app/", "domcontentloaded")]
    assert clock.sleeps == [8.0]


def test_keepalive_wakes_sleeping_app_inside_iframe() -> None:
    clock = _FakeClock()
    iframe = _FakeContext(visible_selectors={"button:has-text('get this app back up')"})
    page = _FakePage(visible_selectors=set(), frames=[iframe])

    def _wake_app() -> None:
        iframe.visible_selectors.clear()
        page.visible_selectors.add("button:has-text('Run Extraction & Hybrid Ranking')")

    iframe.on_click_map["button:has-text('get this app back up')"] = _wake_app

    status = keep_alive.run_keepalive_session(
        page,
        "https://example.streamlit.app/",
        hold_seconds=5.0,
        screenshot_path=None,
        monotonic_fn=clock.monotonic,
        sleep_fn=clock.sleep,
    )

    assert status == "woken"
    assert clock.sleeps == [5.0]


def test_keepalive_st_exception_fails_even_if_container_exists(tmp_path: Path) -> None:
    clock = _FakeClock()
    page = _FakePage(
        visible_selectors={"[data-testid='stAppViewContainer']", "[data-testid='stException']"}
    )
    shot_path = str(tmp_path / "st_exception.png")

    with pytest.raises(RuntimeError, match="error banner"):
        keep_alive.run_keepalive_session(
            page,
            "https://example.streamlit.app/",
            screenshot_path=shot_path,
            monotonic_fn=clock.monotonic,
            sleep_fn=clock.sleep,
        )

    assert page.screenshots == [shot_path]


def test_keepalive_error_banner_captures_screenshot(tmp_path: Path) -> None:
    clock = _FakeClock()
    page = _FakePage(visible_selectors={"text=Error running app"})
    shot_path = str(tmp_path / "fail.png")

    with pytest.raises(RuntimeError, match="error banner"):
        keep_alive.run_keepalive_session(
            page,
            "https://example.streamlit.app/",
            screenshot_path=shot_path,
            monotonic_fn=clock.monotonic,
            sleep_fn=clock.sleep,
        )

    assert page.screenshots == [shot_path]


def test_keepalive_timeout_captures_screenshot(tmp_path: Path) -> None:
    clock = _FakeClock()
    page = _FakePage(visible_selectors=set())
    shot_path = str(tmp_path / "timeout.png")

    with pytest.raises(TimeoutError, match="Neither live app UI nor wake-up screen"):
        keep_alive.run_keepalive_session(
            page,
            "https://example.streamlit.app/",
            initial_wait_ms=1_500,
            poll_interval_s=0.5,
            screenshot_path=shot_path,
            monotonic_fn=clock.monotonic,
            sleep_fn=clock.sleep,
        )

    assert page.screenshots == [shot_path]
