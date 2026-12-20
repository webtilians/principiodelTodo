import asyncio
import json
from types import SimpleNamespace

import pytest

from src.infinito3 import tool_latency
from observatory.tool_latency_report import summarize


def run(method="tools/call", name="recall", result=None, failure=None, args=None):
    ctx = SimpleNamespace(method=method, params={"name": name, "arguments": args or {}})

    async def next_call(received):
        assert received is ctx
        if failure is not None:
            raise failure
        return result

    return asyncio.run(tool_latency.ToolTiming("remote")(ctx, next_call))


def rows(capsys):
    lines = capsys.readouterr().err.splitlines()
    return [json.loads(line[len(tool_latency.PREFIX):]) for line in lines
            if line.startswith(tool_latency.PREFIX)]


def test_return_is_unchanged_and_only_metadata_is_written(capsys):
    result = SimpleNamespace(is_error=False, content="private-response")
    assert run(result=result, args={"query": "private-query"}) is result
    [row] = rows(capsys)
    assert set(row) == {"v", "surface", "tool", "outcome", "duration_ms"}
    assert row["tool"] == "recall" and row["outcome"] == "returned"
    assert row["duration_ms"] >= 0
    assert "private" not in json.dumps(row)


def test_unknown_names_and_mcp_errors(capsys):
    result = {"isError": True, "content": "private-response"}
    assert run(name="private-name", result=result) is result
    [row] = rows(capsys)
    assert row["tool"] == "unknown" and row["outcome"] == "mcp_error"


def test_sdk_error_flag(capsys):
    run(result=SimpleNamespace(is_error=True))
    assert rows(capsys)[0]["outcome"] == "mcp_error"


@pytest.mark.parametrize("error,outcome", [(RuntimeError("private-error"), "exception"),
                                           (asyncio.CancelledError(), "cancelled")])
def test_failure_is_preserved(capsys, error, outcome):
    with pytest.raises(type(error)):
        run(failure=error)
    [row] = rows(capsys)
    assert row["outcome"] == outcome and "private-error" not in json.dumps(row)


def test_no_event_for_discovery(capsys):
    assert run(method="tools/list", result=42) == 42
    assert rows(capsys) == []


def test_flag(monkeypatch):
    server = SimpleNamespace(middleware=[])
    monkeypatch.setenv("INFINITO_TOOL_TIMING", "off")
    tool_latency.install(server, "local")
    assert not server.middleware
    monkeypatch.setenv("INFINITO_TOOL_TIMING", "on")
    tool_latency.install(server, "local")
    assert len(server.middleware) == 1


def test_logging_failure_does_not_change_return(monkeypatch):
    class Broken:
        def write(self, text):
            raise OSError("broken")
    with monkeypatch.context() as patch:
        patch.setattr(tool_latency.sys, "stderr", Broken())
        assert run(result=42) == 42


def test_report_counts_and_quantiles():
    def event(ms, outcome):
        return tool_latency.PREFIX + json.dumps(
            {"v": 1, "duration_ms": ms, "surface": "remote", "tool": "recall", "outcome": outcome})
    [row] = summarize(["noise", event(1, "returned"), event(2, "returned"), event(100, "exception"),
                       event(-1, "returned"), event(3, "cancelled")])
    assert row["calls"] == 4 and row["returned"] == 2 and row["exceptions"] == 1 and row["cancelled"] == 1
    assert row["p50_ms"] == 2.5 and row["p95_ms"] == 100 and row["p99_ms"] is None
    assert row["total_ms"] == 106
