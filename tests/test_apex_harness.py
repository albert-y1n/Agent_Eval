import httpx

from agent_eval.harnesses import apex_claude


def test_configure_apps_retries_transient_startup_failure(monkeypatch) -> None:
    statuses = iter([503, 204])
    calls = 0

    def fake_post(url: str, **kwargs) -> httpx.Response:
        nonlocal calls
        calls += 1
        request = httpx.Request("POST", url)
        return httpx.Response(next(statuses), request=request)

    monkeypatch.setattr(apex_claude.httpx, "post", fake_post)
    monkeypatch.setattr(apex_claude.time, "sleep", lambda _seconds: None)

    apex_claude._configure_apps("http://127.0.0.1:1234", {}, timeout=1)

    assert calls == 2
