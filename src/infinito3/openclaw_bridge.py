"""OC-01: the bridge's command line: health, inventory, one harmless call, diff and gap report.

    python -m infinito3.openclaw_bridge health
    python -m infinito3.openclaw_bridge sessions
    python -m infinito3.openclaw_bridge inventory [--offline] [--session KEY] [--out FILE]
    python -m infinito3.openclaw_bridge probe [--tool agents_list|session_status] [--session KEY]
    python -m infinito3.openclaw_bridge diff OLD.json NEW.json
    python -m infinito3.openclaw_bridge gaps SNAPSHOT.json
    python -m infinito3.openclaw_bridge policy
    python -m infinito3.openclaw_bridge invoke CAPABILITY_ID --args '{"...": "..."}' [--key KEY]

The gateway is the official OpenClaw one, running apart (integrations/openclaw/README.md). Where it is and which
version was reviewed come from INFINITO_OPENCLAW_URL (default ws://127.0.0.1:18789) and INFINITO_OPENCLAW_VERSION
(default the pinned one); its token from OPENCLAW_GATEWAY_TOKEN, read when a connection opens and never written down.

health, sessions and inventory only read. probe runs one read tool that asks no model, agents_list by default (the
configured agents) or session_status (the state of a session): the harmless call of OC-01's acceptance. It runs only
when the gateway's version is the pinned one and the bridge's policy allows it, and the command fails (exit 1) unless
the gateway reported the tool returned. Snapshots go to ~/.infinito/openclaw/ unless --out says otherwise; they keep
no secret.

--session names the session whose tools.effective preview is read (default INFINITO_OPENCLAW_SESSION). The gateway
has no "main" session until one exists; `sessions` lists the keys it has, and OpenClaw's own command line creates
one without running anything (integrations/openclaw/README.md).

policy shows the owner's policy (~/.infinito/openclaw/policy.json) and invoke runs one tool through the dispatcher
(openclaw_dispatch.py, OC-03): what needs a yes is asked at this terminal, with a code to type back.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import List, Optional

from . import openclaw_catalog as catalog
from .openclaw_gateway import (READ_SCOPES, BridgeRefused, GatewayClient, GatewayConfig, GatewayError, discover,
                               invoke_http, list_sessions, session_from_env)

HOME = Path.home() / ".infinito" / "openclaw"
# Read tools that ask no model. On 2026.12.12 for Windows session_status fails inside OpenClaw (500, "Bundled plugin
# dirName must be a single directory"), so the default is agents_list (docs/INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md).
PROBE_TOOLS = ("agents_list", "session_status")
PROBE_TOOL = PROBE_TOOLS[0]


def _print(data) -> None:
    sys.stdout.write(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def health(config: GatewayConfig) -> dict:
    with GatewayClient(config, scopes=READ_SCOPES) as client:
        assert client.hello is not None
        answer = {"connected": True, **client.hello.summary()}
        try:
            payload = client.call("health")
            answer["health"] = {"ok": True, "keys": sorted(payload) if isinstance(payload, dict) else None}
        except GatewayError as error:
            answer["health"] = {"ok": False, "error": error.code}
        return answer


def inventory(config: GatewayConfig, *, offline: bool = False, session_key: Optional[str] = None,
              enabled: List[str] = ()) -> dict:
    if offline:
        return catalog.build(version=config.pinned_version, enabled=enabled)
    with GatewayClient(config, scopes=READ_SCOPES) as client:
        found = discover(client, session_key=session_key)
    return catalog.build(version=config.pinned_version, discovery=found, enabled=enabled)


def sessions(config: GatewayConfig) -> dict:
    with GatewayClient(config, scopes=READ_SCOPES) as client:
        found = list_sessions(client)
    return {"count": len(found), "sessions": found}


def probe(config: GatewayConfig, *, session_key: Optional[str] = None, tool: str = PROBE_TOOL) -> dict:
    """One harmless call with no model, if the version and the policy allow it."""
    if tool not in PROBE_TOOLS:
        raise BridgeRefused(f"the probe runs one of {', '.join(PROBE_TOOLS)}, not {tool}")
    with GatewayClient(config, scopes=READ_SCOPES) as client:
        assert client.hello is not None
        if not client.hello.version_matches:
            raise BridgeRefused(f"the gateway is {client.hello.server_version}, the reviewed version is "
                                f"{config.pinned_version}: list, never run, until the new version is reviewed")
    allowed, why = catalog.tool_policy(tool, catalog.RISK[tool])
    if not allowed:
        raise BridgeRefused(why or "the policy does not allow the probe")
    result = invoke_http(config, tool, {}, session_key=session_key,
                         idempotency_key="infinito-probe-" + uuid.uuid4().hex)
    return {"tool": tool, **result.to_dict()}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m infinito3.openclaw_bridge", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("health", help="connect, check the version and ask the gateway's health")
    commands.add_parser("sessions", help="the gateway's session keys (sessions.list), to pass as --session")
    listing = commands.add_parser("inventory", help="the global inventory, documented and live")
    listing.add_argument("--offline", action="store_true", help="the documented baseline only, no gateway")
    listing.add_argument("--session", help="also the preview of this session's tools (tools.effective)")
    listing.add_argument("--enable", default="", help="tools the owner enables beyond the read profile, comma-separated")
    listing.add_argument("--out", help="where to save the snapshot (default ~/.infinito/openclaw/inventory-*.json)")
    one = commands.add_parser("probe", help="the harmless call: one read tool, no model")
    one.add_argument("--tool", choices=PROBE_TOOLS, default=PROBE_TOOL)
    one.add_argument("--session")
    compare = commands.add_parser("diff", help="what changed between two snapshots")
    compare.add_argument("old")
    compare.add_argument("new")
    report = commands.add_parser("gaps", help="every entry that cannot run, grouped by why")
    report.add_argument("snapshot")
    commands.add_parser("policy", help="the owner's policy as the dispatcher reads it")
    run = commands.add_parser("invoke", help="run one tool through INFINITO's dispatcher")
    run.add_argument("capability")
    run.add_argument("--args", default="{}", help="the tool's arguments, a JSON object")
    run.add_argument("--key", help="idempotency key: the same key never runs twice")
    run.add_argument("--session")
    args = parser.parse_args(argv)
    config = GatewayConfig.from_env()
    session = getattr(args, "session", None) or session_from_env()
    try:
        if args.command == "health":
            _print(health(config))
        elif args.command == "sessions":
            _print(sessions(config))
        elif args.command == "inventory":
            enabled = [name.strip() for name in args.enable.split(",") if name.strip()]
            snapshot = inventory(config, offline=args.offline, session_key=session, enabled=enabled)
            stamp = snapshot["generated_at"].replace(":", "").replace("-", "")[:15]
            path = Path(args.out) if args.out else HOME / f"inventory-{snapshot['pinned_version']}-{stamp}.json"
            catalog.save(snapshot, path)
            _print({"saved": str(path), "live": snapshot["live"], "digest": snapshot["digest"],
                    "counts": snapshot["counts"], "notes": snapshot["notes"], "gateway": snapshot["gateway"]})
        elif args.command == "probe":
            answer = probe(config, session_key=session, tool=args.tool)
            _print(answer)
            if answer.get("outcome") != "succeeded":
                return 1
        elif args.command == "diff":
            _print(catalog.diff(catalog.load(Path(args.old)), catalog.load(Path(args.new))))
        elif args.command == "gaps":
            _print(catalog.gaps(catalog.load(Path(args.snapshot))))
        elif args.command == "policy":
            from .openclaw_dispatch import POLICY_FILE, STATE, Policy

            _print({"path": str(STATE / POLICY_FILE), **Policy.load(STATE / POLICY_FILE).to_dict()})
        elif args.command == "invoke":
            from .openclaw_dispatch import Dispatcher, TtyApprover, default_approver

            approver = default_approver() if os.environ.get("INFINITO_OPENCLAW_APPROVER") else TtyApprover()
            dispatcher = Dispatcher(config, approver=approver)
            _print(dispatcher.invoke(args.capability, json.loads(args.args), idempotency_key=args.key,
                                     session_key=session))
    except (BridgeRefused, GatewayError, FileNotFoundError, ValueError) as error:
        sys.stderr.write(f"{type(error).__name__}: {error}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
