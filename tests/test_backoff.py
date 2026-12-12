"""Tests for Adzuna fetch backoff on 429/5xx responses (fake responses only)."""

import requests
import pytest

import src.scout.tools as tools


class FakeResp:
    def __init__(self, status_code, json_data=None, text=""):
        self.status_code = status_code
        self._json = json_data or {}
        self.text = text

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error", response=self)


def _no_real_cache(monkeypatch, tmp_path):
    """Force the cache into a temp dir so pytest never touches the real .cache/."""
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)


def test_backoff_retries_then_succeeds(monkeypatch, tmp_path):
    _no_real_cache(monkeypatch, tmp_path)
    calls = {"n": 0}
    sleeps = []

    def fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            return FakeResp(429, text="rate limited")
        return FakeResp(200, json_data={"count": 5, "results": []})

    monkeypatch.setattr(tools.requests, "get", fake_get)
    monkeypatch.setattr(tools.time, "sleep", lambda s: sleeps.append(s))

    data = tools._fetch_page("in", 1, "Data Analyst", "Bangalore")
    assert data == {"count": 5, "results": []}
    assert calls["n"] == 3
    assert sleeps == [1, 2]


def test_backoff_exhausts_on_persistent_5xx(monkeypatch, tmp_path):
    _no_real_cache(monkeypatch, tmp_path)
    def fake_get(url, params=None, timeout=None):
        return FakeResp(500, text="server error")

    monkeypatch.setattr(tools.requests, "get", fake_get)
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)

    with pytest.raises(requests.HTTPError):
        tools._fetch_page("in", 1, "Data Analyst", "Bangalore")


def test_backoff_immediate_success_no_sleep(monkeypatch, tmp_path):
    _no_real_cache(monkeypatch, tmp_path)
    calls = {"n": 0}
    sleeps = []

    def fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        return FakeResp(200, json_data={"count": 1, "results": [{}]})

    monkeypatch.setattr(tools.requests, "get", fake_get)
    monkeypatch.setattr(tools.time, "sleep", lambda s: sleeps.append(s))

    data = tools._fetch_page("in", 1, "Data Analyst", "Bangalore")
    assert data == {"count": 1, "results": [{}]}
    assert calls["n"] == 1
    assert sleeps == []