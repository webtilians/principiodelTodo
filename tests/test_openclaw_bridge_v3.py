"""OC-01: the OpenClaw bridge against a fake gateway that speaks the documented protocol. No real network, no model,
no OpenClaw installed: tests/openclaw_fake_gateway.py answers on a loopback port."""
import json
import socket
import struct

import pytest

from src.infinito3 import openclaw_bridge, openclaw_catalog as catalog
from src.infinito3.openclaw_gateway import (BridgeRefused, GatewayClient, GatewayConfig, GatewayError, Hello,
                                            discover, invoke_http, outcome_of, read_hello)
from src.infinito3.openclaw_ws import ConnectionClosed, WebSocket, WebSocketError, accept_key, encode_frame
from tests.openclaw_fake_gateway import FakeGateway, frame

TOKEN = "secret-token"
ENV = {"OPENCLAW_GATEWAY_TOKEN": TOKEN}
VERSION = "2026.12.12"


@pytest.fixture
def gateway():
    fake = FakeGateway(token=TOKEN, version=VERSION).start()
    yield fake
    fake.stop()


def config_for(fake, **extra):
    config = GatewayConfig(url=fake.url, timeout=5.0)
    for name, value in extra.items():
        setattr(config, name, value)
    return config


# The WebSocket client, frame by frame.

class FakeSocket:
    def __init__(self, incoming: bytes):
        self.incoming, self.sent, self.timeout = incoming, b"", None

    def recv(self, size):
        data, self.incoming = self.incoming[:size], self.incoming[size:]
        return data

    def sendall(self, data):
        self.sent += data

    def settimeout(self, value):
        self.timeout = value

    def close(self):
        pass


def unmask(data: bytes):
    """The opcode and payload of the first frame a client sent."""
    opcode, length = data[0] & 0x0F, data[1] & 0x7F
    assert data[1] & 0x80, "client frames are masked"
    at = 2
    if length == 126:
        length, at = struct.unpack("!H", data[2:4])[0], 4
    elif length == 127:
        length, at = struct.unpack("!Q", data[2:10])[0], 10
    key = data[at:at + 4]
    payload = data[at + 4:at + 4 + length]
    return opcode, bytes(byte ^ key[i % 4] for i, byte in enumerate(payload))


def test_accept_key_is_the_rfc_example():
    assert accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="


@pytest.mark.parametrize("size", [0, 125, 126, 65535, 65536])
def test_client_frames_are_masked_at_every_length(size):
    payload = bytes(range(256)) * (size // 256) + bytes(range(size % 256))
    opcode, data = unmask(encode_frame(0x1, payload))
    assert opcode == 0x1 and data == payload


def test_ping_is_answered_and_fragments_join():
    incoming = frame(0x9, b"hi") + frame(0x1, b'{"a":', final=False) + frame(0x0, b"1}")
    sock = FakeSocket(incoming)
    ws = WebSocket(sock)
    assert ws.recv() == '{"a":1}'
    assert unmask(sock.sent) == (0xA, b"hi")


def test_a_masked_server_frame_is_refused():
    with pytest.raises(WebSocketError, match="must not mask"):
        WebSocket(FakeSocket(frame(0x1, b"x", masked=True))).recv()


def test_an_oversized_message_is_refused_before_it_is_read():
    ws = WebSocket(FakeSocket(frame(0x1, b"x" * 200)), max_message=100)
    with pytest.raises(WebSocketError, match="over the limit"):
        ws.recv()
    fragmented = frame(0x1, b"x" * 60, final=False) + frame(0x0, b"x" * 60)
    with pytest.raises(WebSocketError, match="over the limit"):
        WebSocket(FakeSocket(fragmented), max_message=100).recv()


def test_close_and_binary_frames():
    with pytest.raises(ConnectionClosed) as closed:
        WebSocket(FakeSocket(frame(0x8, struct.pack("!H", 1008) + b"bye"))).recv()
    assert closed.value.code == 1008 and closed.value.reason == "bye"
    with pytest.raises(WebSocketError, match="binary"):
        WebSocket(FakeSocket(frame(0x2, b"\x00"))).recv()


def test_a_wrong_accept_key_fails_the_handshake():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    import threading

    def answer():
        conn, _ = server.accept()
        conn.recv(4096)
        conn.sendall(b"HTTP/1.1 101 OK\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: nope\r\n\r\n")
        conn.close()

    threading.Thread(target=answer, daemon=True).start()
    with pytest.raises(WebSocketError, match="Accept"):
        WebSocket.connect(f"ws://127.0.0.1:{server.getsockname()[1]}", timeout=5)
    server.close()


# Connecting to the gateway.

def test_connect_speaks_protocol_4_as_a_loopback_backend(gateway):
    with GatewayClient(config_for(gateway), environ=ENV) as client:
        assert client.hello.protocol == 4 and client.hello.server_version == VERSION
        assert client.hello.version_matches
        assert client.challenge == {"nonce": "n-1", "ts": 1}
    sent = gateway.connects[0]
    assert sent["minProtocol"] == sent["maxProtocol"] == 4
    assert sent["client"]["id"] == "gateway-client" and sent["client"]["mode"] == "backend"
    assert sent["role"] == "operator" and sent["scopes"] == ["operator.read"]
    assert sent["auth"] == {"token": TOKEN} and "device" not in sent


def test_connect_works_without_a_challenge(gateway):
    gateway.challenge = False
    with GatewayClient(config_for(gateway), environ=ENV) as client:
        assert client.challenge is None and client.hello.version_matches


def test_a_wrong_token_is_refused_and_the_secret_is_never_in_the_summary(gateway):
    with pytest.raises(GatewayError) as refused:
        GatewayClient(config_for(gateway), environ={"OPENCLAW_GATEWAY_TOKEN": "wrong"}).open()
    assert refused.value.code == "UNAUTHORIZED"
    with GatewayClient(config_for(gateway), environ=ENV) as client:
        assert TOKEN not in json.dumps(client.hello.summary())


def test_no_secret_means_no_connection(gateway):
    with pytest.raises(BridgeRefused, match="OPENCLAW_GATEWAY_TOKEN"):
        GatewayClient(config_for(gateway), environ={}).open()
    assert gateway.connects == []


@pytest.mark.parametrize("url,allow,ok", [
    ("ws://127.0.0.1:18789", False, True), ("ws://localhost:18789", False, True), ("ws://[::1]:18789", False, True),
    ("ws://10.0.0.5:18789", False, False), ("ws://gateway.example:18789", True, False),
    ("wss://gateway.example:18789", True, True), ("http://127.0.0.1:18789", False, False),
])
def test_only_loopback_or_an_allowed_tls_gateway(url, allow, ok):
    config = GatewayConfig(url=url, allow_remote=allow)
    if ok:
        config.check()
    else:
        with pytest.raises(BridgeRefused):
            config.check()


def test_another_protocol_is_refused(gateway):
    gateway.protocol = 5
    with pytest.raises(GatewayError) as refused:
        GatewayClient(config_for(gateway), environ=ENV).open()
    assert refused.value.code == "PROTOCOL_MISMATCH"
    with pytest.raises(GatewayError, match="protocol"):
        read_hello({"type": "hello-ok", "protocol": 3}, VERSION)


def test_events_between_answers_are_skipped_and_pings_answered(gateway):
    def noise(conn, request):
        conn.send(frame(0x9, b"p"))
        conn.send_json({"type": "event", "event": "tick", "payload": {}, "seq": 7})
    gateway.before_answer = noise
    with GatewayClient(config_for(gateway), environ=ENV) as client:
        assert client.call("health") == {"ok": True, "uptimeMs": 1}
        assert {"event": "tick", "seq": 7} in client.events


def test_version_mismatch_is_reported(gateway):
    gateway.version = "v2026.12.15-beta.1"
    with GatewayClient(config_for(gateway), environ=ENV) as client:
        assert not client.hello.version_matches
        assert client.hello.summary()["version_matches"] is False
    assert Hello(protocol=4, server_version="v2026.12.12", pinned_version="2026.12.12").version_matches


# Discovery and the global inventory.

CATALOG = {"groups": [
    {"id": "sessions", "tools": [
        {"name": "session_status", "source": "core", "parameters": {"type": "object", "properties": {}}},
        {"name": "sessions_list", "source": "core", "parameters": {"type": "object"}},
        {"name": "get_goal", "source": "core"},
    ]},
    {"id": "fs", "tools": [{"name": "read", "source": "core", "parameters": {"type": "object"}},
                           {"name": "exec", "source": "core", "parameters": {"type": "object"}}]},
    {"id": "other", "tools": [
        {"name": "secrets", "source": "core", "parameters": {"type": "object"}},
        {"name": "dispatch_action", "source": "core", "parameters": {"type": "object"}},
        {"name": "infinito__recall", "source": "plugin", "pluginId": "bundle-mcp", "parameters": {"type": "object"}},
        {"name": "mystery_tool", "source": "plugin", "pluginId": "thirdparty", "parameters": {"type": "object"}},
    ]},
]}


EFFECTIVE = {
    "agentId": "main", "profile": "minimal",
    "groups": [{"id": "core", "label": "Core", "source": "core",
                "tools": [{"id": "session_status", "source": "core", "label": "Session status"}]}],
    "toolAccess": {"checked": "live-session",
                   "profiles": [{"profile": "minimal", "source": "tools.profile", "active": True}],
                   "tools": [{"id": "session_status", "status": "available", "reasons": []},
                             {"id": "sessions_list", "status": "excluded",
                              "reasons": [{"kind": "profile", "label": "minimal profile", "source": "tools.profile"}]},
                             {"id": "exec", "status": "excluded",
                              "reasons": [{"kind": "profile", "label": "minimal profile"},
                                          {"kind": "deny", "label": "Denied by tools.deny", "source": "tools.deny"}]}]},
    "notices": [{"id": "mcp-not-yet-connected", "severity": "info", "message": "MCP servers are still connecting."}],
}


def live_gateway(fake):
    fake.methods.update({
        "tools.catalog": CATALOG,
        # The shape 2026.12.12 answers (seen live on 15/12/2026): the offered tools in groups, every tool's access
        # in toolAccess, notices by id.
        "tools.effective": EFFECTIVE,
        "plugins.list": {"plugins": [{"id": "whatsapp", "version": VERSION, "enabled": True},
                                     {"id": "thirdparty", "enabled": True},
                                     {"id": "discord", "enabled": False}]},
        "channels.status": {"channels": {"whatsapp": {"configured": True, "running": True,
                                                      "accounts": {"+34600000000": {"linked": True}}},
                                         "telegram": {"configured": False}}},
        "models.list": {"models": [{"provider": "ollama", "id": "qwen3:8b", "available": True,
                                    "contextWindow": 32768}]},
        "node.list": {"nodes": [{"nodeId": "iphone-abc", "displayName": "iPhone de Enrique", "platform": "ios",
                                 "caps": ["camera", "location"], "connected": True}]},
        "skills.status": {"skills": [{"name": "weather", "eligible": True}]},
        "commands.list": {"commands": [{"name": "status"}]},
    })
    fake.errors["commands.list"] = {"code": "FORBIDDEN", "message": "missing scope",
                                    "details": {"code": "MISSING_SCOPE", "missingScope": "operator.admin"}}


def live_snapshot(fake, **extra):
    live_gateway(fake)
    with GatewayClient(config_for(fake), environ=ENV) as client:
        found = discover(client, session_key="main")
    return catalog.build(version=VERSION, discovery=found, generated_at="2026-12-15T12:00:00+00:00", **extra), found


def test_discovery_reads_every_method_and_records_each_failure(gateway):
    live_gateway(gateway)
    with GatewayClient(config_for(gateway), environ=ENV) as client:
        found = discover(client)
    assert found["sources"]["tools_catalog"]["ok"] and found["sources"]["nodes"] == {"method": "node.list", "ok": True}
    assert found["sources"]["tools_effective"] == {"method": "tools.effective", "ok": False,
                                                   "error": "skipped: no session key given"}
    assert found["sources"]["commands"] == {"method": "commands.list", "ok": False, "error": "FORBIDDEN",
                                            "missing_scope": "operator.admin"}
    methods = [request["method"] for request in gateway.requests]
    assert "tools.invoke" not in methods and not any(m.startswith(("plugins.install", "config")) for m in methods)


def test_the_live_inventory_gives_each_tool_a_state_and_a_reason(gateway):
    snapshot, _ = live_snapshot(gateway)
    entries = {entry["id"]: entry for entry in snapshot["entries"]}
    tool = lambda name: entries[f"openclaw:tool:{name}"]
    assert tool("session_status")["status"] == "available" and tool("session_status")["risk"] == "read"
    assert tool("session_status")["schema_hash"] and tool("session_status")["in_effective_session"] is True
    assert tool("sessions_list")["status"] == "blocked" and "enable" in tool("sessions_list")["reason"]
    assert tool("get_goal")["status"] == "unverified" and "schema" in tool("get_goal")["reason"]
    assert tool("read")["status"] == "blocked" and "OC-05" in tool("read")["reason"]
    assert tool("exec")["status"] == "blocked" and tool("exec")["risk"] == "admin"
    assert tool("secrets")["status"] == "blocked" and "vault" in tool("secrets")["reason"]
    assert "bypass" in tool("dispatch_action")["reason"]
    assert tool("infinito__recall")["status"] == "blocked" and "loop" in tool("infinito__recall")["reason"]
    mystery = tool("mystery_tool")
    assert mystery["risk"] == "admin" and mystery["status"] == "blocked"
    assert "not in the documented baseline" in mystery["reason"] and mystery["risk_note"]
    # Documented, but not in this installation: listed, never runnable.
    assert tool("message")["status"] == "unavailable"
    assert tool("message")["documented"] and tool("message")["last_verified_at"] is None
    assert all(entry["status"] != "available" or entry["risk"] == "read" for entry in snapshot["entries"])
    assert "tools.effective notice: mcp-not-yet-connected" in snapshot["notes"]


def test_enabling_a_tool_is_the_owners_choice_and_never_lifts_the_hard_blocks(gateway):
    snapshot, _ = live_snapshot(gateway, enabled=["read", "sessions_list", "secrets", "infinito__recall"])
    entries = {entry["name"]: entry for entry in snapshot["entries"] if entry["kind"] == "tool"}
    assert entries["read"]["status"] == "available" and entries["sessions_list"]["status"] == "available"
    assert entries["secrets"]["status"] == "blocked" and entries["infinito__recall"]["status"] == "blocked"
    assert snapshot["policy"]["enabled"] == ["infinito__recall", "read", "secrets", "sessions_list"]


def test_plugins_channels_models_nodes_and_skills_are_inventoried_without_personal_identifiers(gateway):
    snapshot, _ = live_snapshot(gateway)
    entries = {entry["id"]: entry for entry in snapshot["entries"]}
    assert entries["openclaw:plugin:whatsapp"]["status"] == "configured"
    assert entries["openclaw:plugin:discord"]["status"] == "blocked"
    third = entries["openclaw:plugin:thirdparty"]
    assert third["status"] == "configured" and "review" in third["reason"] and not third["documented"]
    assert entries["openclaw:plugin:slack"]["status"] == "unavailable"
    assert entries["openclaw:plugin:slack"]["install"].startswith("openclaw plugins install npm:@openclaw/slack@")
    whatsapp = entries["openclaw:channel:whatsapp"]
    assert whatsapp["status"] == "configured" and whatsapp["accounts"] == 1 and whatsapp["connected"] is True
    assert entries["openclaw:channel:telegram"]["status"] == "discovered"
    assert entries["openclaw:channel:signal"]["status"] == "unavailable"
    assert entries["openclaw:model:ollama/qwen3:8b"]["status"] == "configured"
    node = next(entry for entry in snapshot["entries"] if entry["kind"] == "node")
    assert node["operations"] == ["camera", "location"] and node["status"] == "blocked"
    assert entries["openclaw:skill:weather"]["status"] == "discovered"
    assert snapshot["sources"]["commands"]["ok"] is False
    text = json.dumps(snapshot)
    for private in ("+34600000000", "iPhone de Enrique", "iphone-abc", TOKEN):
        assert private not in text


def test_the_offline_inventory_lists_everything_documented_and_runs_nothing():
    snapshot = catalog.build(version=VERSION, generated_at="2026-12-15T12:00:00+00:00")
    kinds = snapshot["counts"]["by_kind"]
    assert sum(kinds["tool"].values()) == 76 and sum(kinds["plugin"].values()) == 187
    assert sum(kinds["channel"].values()) == 28  # 27 channel plugins and the built-in WebChat
    assert snapshot["counts"]["available"] == 0 and snapshot["live"] is False
    entries = {entry["id"]: entry for entry in snapshot["entries"]}
    assert entries["openclaw:tool:message"]["status"] == "unverified"
    assert entries["openclaw:plugin:whatsapp"]["status"] == "unavailable"
    assert entries["openclaw:plugin:whatsapp"]["install"] == \
        f"openclaw plugins install npm:@openclaw/whatsapp@{VERSION}  (pin the version)"
    assert entries["openclaw:plugin:telegram"]["status"] == "unverified"  # ships with the core package
    assert entries["openclaw:channel:webchat"]["status"] == "unverified"
    again = catalog.build(version=VERSION, generated_at="2027-01-01T00:00:00+00:00")
    assert again["digest"] == snapshot["digest"]


def test_every_documented_tool_has_a_reviewed_risk():
    doc = catalog.documented(VERSION)
    names = {tool["name"] for tool in doc["tools"]}
    assert names <= set(catalog.RISK), sorted(names - set(catalog.RISK))
    assert set(catalog.RISK) - names <= set(doc["aliases"])
    assert {p["distribution"] for p in doc["plugins"]} == {"core", "external", "source_only"}
    assert len(doc["plugins"]) == 187 and len({p["id"] for p in doc["plugins"]}) == 187


def test_diff_and_gaps(gateway, tmp_path):
    offline = catalog.build(version=VERSION, generated_at="2026-12-15T12:00:00+00:00")
    live, _ = live_snapshot(gateway)
    change = catalog.diff(offline, live)
    assert "openclaw:tool:mystery_tool" in change["added"]
    status = next(item for item in change["changed"] if item["id"] == "openclaw:tool:session_status")
    assert status["changes"]["status"] == ["unverified", "available"]
    report = catalog.gaps(live)
    assert report["available"] == 1
    assert any("loop" in group["why"] and "openclaw:tool:infinito__recall" in group["ids"]
               for group in report["groups"])
    path = catalog.save(live, tmp_path / "snap.json")
    assert catalog.load(path)["digest"] == live["digest"]
    with pytest.raises(ValueError):
        (tmp_path / "other.json").write_text("{}", encoding="utf-8")
        catalog.load(tmp_path / "other.json")


# Running one tool over HTTP.

@pytest.mark.parametrize("status,body,expected", [
    (200, {"ok": True, "result": 1}, "succeeded"), (200, {"ok": False}, "unknown"), (200, "not json", "unknown"),
    (400, {"ok": False}, "refused"), (401, None, "refused"), (403, {"ok": False}, "refused"),
    (404, {"ok": False}, "refused"), (408, None, "not_run"), (429, None, "not_run"), (503, None, "not_run"),
    (500, {"ok": False, "error": {"type": "tool_error"}}, "failed"), (500, None, "unknown"), (502, None, "unknown"),
    (None, None, "unknown"),
])
def test_outcomes_never_assume_success(status, body, expected):
    assert outcome_of(status, body) == expected


def test_invoke_sends_the_tool_by_name_with_the_bearer_token(gateway):
    result = invoke_http(config_for(gateway), "session_status", {"a": 1}, session_key="main",
                         idempotency_key="k-1", environ=ENV)
    assert result.outcome == "succeeded" and result.result == {"echo": "session_status"}
    assert gateway.invocations == [{"tool": "session_status", "args": {"a": 1}, "sessionKey": "main",
                                    "idempotencyKey": "k-1"}]
    assert gateway.http_headers[-1]["authorization"] == f"Bearer {TOKEN}"
    assert TOKEN not in json.dumps(result.to_dict())


def test_invoke_reports_refusals_waits_and_ambiguity(gateway):
    config = config_for(gateway)
    gateway.invoke = lambda body: (403, {"ok": False, "error": {"type": "policy", "message": "blocked",
                                                                "requiresApproval": True}}, {})
    refused = invoke_http(config, "message", {}, environ=ENV)
    assert refused.outcome == "refused" and refused.requires_approval and refused.result is None
    gateway.invoke = lambda body: (503, {"ok": False}, {"Retry-After": "3"})
    later = invoke_http(config, "session_status", {}, environ=ENV)
    assert later.outcome == "not_run" and later.retry_after == 3.0
    gateway.invoke = lambda body: (None, None, {})
    dropped = invoke_http(config, "message", {}, environ=ENV)
    assert dropped.outcome == "unknown" and dropped.status is None
    gateway.invoke = lambda body: (200, b"<html>", {})
    assert invoke_http(config, "session_status", {}, environ=ENV).outcome == "unknown"
    with pytest.raises(BridgeRefused):
        invoke_http(config, "", {}, environ=ENV)


def test_probe_is_one_harmless_call_and_needs_the_reviewed_version(gateway, monkeypatch):
    monkeypatch.setenv("OPENCLAW_GATEWAY_TOKEN", TOKEN)
    result = openclaw_bridge.probe(config_for(gateway))
    # agents_list by default: session_status fails inside OpenClaw 2026.12.12 on Windows (seen live, 15/12/2026).
    assert result["tool"] == "agents_list" and result["outcome"] == "succeeded"
    assert gateway.invocations[-1]["tool"] == "agents_list"
    assert gateway.invocations[-1]["idempotencyKey"].startswith("infinito-probe-")
    result = openclaw_bridge.probe(config_for(gateway), session_key="agent:main:dashboard:1", tool="session_status")
    assert result["tool"] == "session_status" and result["outcome"] == "succeeded"
    assert gateway.invocations[-1]["sessionKey"] == "agent:main:dashboard:1"
    count = len(gateway.invocations)
    with pytest.raises(BridgeRefused, match="one of agents_list, session_status"):
        openclaw_bridge.probe(config_for(gateway), tool="exec")
    gateway.version = "2026.12.15"
    with pytest.raises(BridgeRefused, match="reviewed version"):
        openclaw_bridge.probe(config_for(gateway))
    assert len(gateway.invocations) == count


def test_a_probe_that_does_not_succeed_fails_the_command(gateway, monkeypatch, capsys):
    monkeypatch.setenv("INFINITO_OPENCLAW_URL", gateway.url)
    monkeypatch.setenv("OPENCLAW_GATEWAY_TOKEN", TOKEN)
    monkeypatch.delenv("INFINITO_OPENCLAW_SESSION", raising=False)
    assert openclaw_bridge.main(["probe"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "succeeded"
    gateway.invoke = lambda body: (500, {"ok": False, "error": {"type": "tool_error",
                                                               "message": "tool execution failed"}}, {})
    assert openclaw_bridge.main(["probe", "--tool", "session_status"]) == 1
    answer = json.loads(capsys.readouterr().out)
    assert answer["outcome"] == "failed" and answer["status"] == 500
    gateway.invoke = lambda body: (200, {"result": "no ok field"}, {})  # never a success from HTTP 200 alone
    assert openclaw_bridge.main(["probe"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "unknown"
    with pytest.raises(SystemExit):
        openclaw_bridge.main(["probe", "--tool", "exec"])


def test_the_command_line_saves_an_inventory_and_reports(tmp_path, monkeypatch, capsys, gateway):
    monkeypatch.setenv("INFINITO_OPENCLAW_URL", gateway.url)
    monkeypatch.setenv("OPENCLAW_GATEWAY_TOKEN", TOKEN)
    live_gateway(gateway)
    offline, live = tmp_path / "offline.json", tmp_path / "live.json"
    assert openclaw_bridge.main(["inventory", "--offline", "--out", str(offline)]) == 0
    assert openclaw_bridge.main(["inventory", "--session", "main", "--out", str(live)]) == 0
    capsys.readouterr()
    assert openclaw_bridge.main(["diff", str(offline), str(live)]) == 0
    assert "openclaw:tool:mystery_tool" in json.loads(capsys.readouterr().out)["added"]
    assert openclaw_bridge.main(["gaps", str(live)]) == 0
    assert json.loads(capsys.readouterr().out)["available"] == 1
    assert openclaw_bridge.main(["health"]) == 0
    health = json.loads(capsys.readouterr().out)
    assert health["connected"] and health["version_matches"] and health["health"]["ok"]
    assert TOKEN not in live.read_text(encoding="utf-8")
    monkeypatch.setenv("INFINITO_OPENCLAW_URL", "ws://10.1.2.3:18789")
    assert openclaw_bridge.main(["health"]) == 2


# What the live gateway taught (OC-01 acceptance on 2026.12.12, 15/12/2026).

def test_the_session_view_is_the_gateways_own_and_never_a_grant_nor_part_of_the_digest(gateway):
    snapshot, _ = live_snapshot(gateway)
    tools = {entry["name"]: entry for entry in snapshot["entries"] if entry["kind"] == "tool"}
    assert snapshot["effective_session"] == [{"name": "session_status", "source": "core"}]
    assert tools["session_status"]["session_access"] == {"status": "available", "reasons": []}
    assert tools["sessions_list"]["session_access"] == {"status": "excluded", "reasons": ["minimal profile"]}
    assert tools["sessions_list"]["in_effective_session"] is False
    exec_tool = tools["exec"]
    assert exec_tool["session_access"]["reasons"] == ["minimal profile", "Denied by tools.deny"]
    assert exec_tool["status"] == "blocked"  # INFINITO's policy decides, whatever the session shows
    assert "tools.effective notice: mcp-not-yet-connected" in snapshot["notes"]
    with GatewayClient(config_for(gateway), environ=ENV) as client:
        without = discover(client)
    plain = catalog.build(version=VERSION, discovery=without, generated_at="2026-12-15T13:00:00+00:00")
    assert plain["effective_session"] is None
    assert all("session_access" not in entry and "in_effective_session" not in entry for entry in plain["entries"])
    assert plain["digest"] == snapshot["digest"]  # the same installation, whichever session was previewed


def test_the_effective_view_reads_both_shapes():
    view, notes = catalog.read_effective({"toolAccess": {"tools": [
        {"id": "get_goal", "status": "available"}, {"id": "write", "status": "excluded", "reasons": ["profile"]},
        {"status": "available"}, "junk", {"id": "x", "status": 3}]}})
    assert view == [{"name": "get_goal", "source": "core"}] and notes == []
    assert catalog.read_access({"toolAccess": {"tools": [{"id": "write", "status": "excluded",
                                                          "reasons": ["profile", "profile", {"kind": "deny"}]}]}}) \
        == {"write": {"status": "excluded", "reasons": ["profile", "deny"]}}
    view, notes = catalog.read_effective({"tools": [{"name": "agents_list", "source": "core"}],
                                          "notices": [{"code": "old-shape"}, "plain"]})
    assert view == [{"name": "agents_list", "source": "core"}]
    assert notes == ["tools.effective notice: old-shape", "tools.effective notice: plain"]
    assert catalog.read_effective({})[1] == ["tools.effective: the session offers no tool, or the answer's shape "
                                             "was not understood"]
    assert catalog.read_access(None) == {} and catalog.read_access({"toolAccess": "x"}) == {}


def test_an_unknown_session_key_says_how_to_find_one(gateway):
    gateway.errors["tools.effective"] = {"code": "INVALID_REQUEST", "message": 'unknown session key "main"'}
    snapshot, found = live_snapshot(gateway)
    assert found["sources"]["tools_effective"]["error"] == "INVALID_REQUEST"
    assert snapshot["effective_session"] is None and snapshot["live"] is True
    assert any("does not know that session key" in note and "openclaw_bridge sessions" in note
               for note in snapshot["notes"])


def test_sessions_lists_keys_and_nothing_else_of_them(gateway, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("INFINITO_OPENCLAW_URL", gateway.url)
    monkeypatch.setenv("OPENCLAW_GATEWAY_TOKEN", TOKEN)
    monkeypatch.delenv("INFINITO_OPENCLAW_SESSION", raising=False)
    gateway.methods["sessions.list"] = {"path": "C:\\Users\\someone\\agent.sqlite", "count": 2, "sessions": [
        {"key": "agent:main:dashboard:930c", "label": "infinito-oc01", "createdVia": "operator",
         "updatedAt": 1797352722931, "sessionRoot": "C:\\Users\\someone\\workspace", "totalTokens": 0},
        {"label": "an entry without a key"}]}
    assert openclaw_bridge.main(["sessions"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out) == {"count": 1, "sessions": [{"key": "agent:main:dashboard:930c", "label": "infinito-oc01",
                                                         "created_via": "operator", "updated_at": 1797352722931}]}
    assert "someone" not in out
    live_gateway(gateway)
    assert openclaw_bridge.main(["inventory", "--out", str(tmp_path / "none.json")]) == 0
    assert not [request for request in gateway.requests if request.get("method") == "tools.effective"]
    monkeypatch.setenv("INFINITO_OPENCLAW_SESSION", "agent:main:dashboard:930c")
    assert openclaw_bridge.main(["inventory", "--out", str(tmp_path / "session.json")]) == 0
    sent = [request for request in gateway.requests if request.get("method") == "tools.effective"]
    assert sent[-1]["params"] == {"sessionKey": "agent:main:dashboard:930c"}
    assert openclaw_bridge.main(["probe"]) == 0
    assert gateway.invocations[-1]["sessionKey"] == "agent:main:dashboard:930c"
