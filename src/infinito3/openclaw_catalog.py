"""OC-01/OC-10: the global inventory of what OpenClaw offers INFINITO, documented and live, with a state for each.

INFINITO is to be the global tool (Enrique, 15/12/2026): every tool, plugin, channel, model, node, skill and command
of the gateway goes in the inventory, enabled or not, each with its state and the reason for it. Being in the
inventory never means being allowed to run (dossier §2): that is the policy's decision, recorded here as a state.

Two sources, never mixed up:
- the documented baseline of the pinned version (assets/openclaw_documented_<version>.json), which lists what that
  release documents even when this installation has not installed it: such an entry is "unavailable", with how to
  incorporate it, never "available";
- the live discovery of one installation (openclaw_gateway.discover): what tools.catalog, plugins.list,
  channels.status, models.list, node.list, skills.status and commands.list answered. The live catalog is the
  authority on what exists; the documented baseline is what it is compared against, and the gaps are reported.

Each entry follows the dossier's data model (§5): id, provider, provider_version, kind, source, plugin_id, schema_ref,
schema_hash, operations, status, required_scopes, risk, requires_confirmation, cost_hint, last_verified_at, and a
reason when it cannot be run. The view per session (tools.effective) is kept apart from the global inventory: it is a
preview of what one session would offer, not a grant.

A snapshot is deterministic (sorted, with a digest of its entries) so two snapshots can be compared (diff) between
releases or installations. It keeps no secrets: no tokens, no account identifiers of the channels, no node names.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ASSETS = Path(__file__).resolve().parent / "assets"
FORMAT = "infinito.openclaw.inventory/1"
PROVIDER = "openclaw"
STATUSES = ("discovered", "configured", "available", "blocked", "unverified", "unavailable")
RISKS = ("read", "sensitive_read", "write", "external_effect", "admin")
KINDS = ("tool", "plugin", "channel", "model", "node", "skill", "command")

# INFINITO's judgement of each documented core tool: how much it can see or change. Unknown tools are "admin" until
# reviewed, the most careful level.
RISK: Dict[str, str] = {}
for _risk, _names in {
    "read": "session_status presence agents_list agents_wait get_goal skills_search skills_read skill_library "
            "tool_search tool_describe github_identity_status wait",
    "sensitive_read": "ls read sessions_list sessions_history sessions_search conversations_list memory_search "
                      "memory_get view_image pdf web_search web_fetch x_search decision_evaluate",
    "write": "write edit apply_patch sessions sessions_create session_project sessions_yield create_goal update_goal "
             "progress_card suggest_task dismiss_task personal_instructions skill_workshop theme screen dashboard "
             "portal canvas show_widget diffs",
    "external_effect": "message conversations_send conversations_turn sessions_send sessions_spawn subagents "
                       "github_publish browser computer mobile_ui image_generate music_generate video_generate tts "
                       "ask_user lobster llm-task tokenjuice",
    "admin": "exec process code_execution terminal secrets gateway plugins openclaw nodes automations cron "
             "dispatch_action",
}.items():
    for _name in _names.split():
        RISK[_name] = _risk

# What is known to cost money or tokens when it runs; anything else is "unknown", never "free".
COST: Dict[str, str] = {}
for _cost, _names in {
    "provider_metered": "web_search x_search image_generate music_generate video_generate tts",
    "model_tokens": "decision_evaluate sessions_spawn subagents conversations_turn llm-task",
    "channel_dependent": "message conversations_send sessions_send",
}.items():
    for _name in _names.split():
        COST[_name] = _cost

# Tools the bridge never runs, whatever the policy enables, and why (dossier §2, §5, §8).
NEVER: Dict[str, str] = {
    "secrets": "credential plane: INFINITO's vault is never exported and the bridge never brokers credentials",
    "gateway": "administrative plane: kept apart from the capability dispatcher",
    "plugins": "administrative plane: installing or enabling plugins is a reviewed change, not a tool call",
    "openclaw": "administrative plane: setup and repair delegation",
    "dispatch_action": "meta-dispatch would bypass the per-tool policy: the bridge names each tool itself",
}
# Families that wait for their own phase of the plan (dossier §9) before the bridge runs them.
PHASE: Dict[str, str] = {}
for _phase, _names in {
    "OC-05 (runtime and files in a sandbox, workers)": "exec process code_execution terminal ls read write edit "
                                                       "apply_patch browser github_publish",
    "OC-06 (channels, mail and automation, one owner per task)": "message conversations_send conversations_turn "
                                                                 "sessions_send automations cron",
    "OC-07 (nodes and devices)": "nodes computer mobile_ui",
    "OC-08 (media and voice)": "image_generate music_generate video_generate tts",
}.items():
    for _name in _names.split():
        PHASE[_name] = _phase
# INFINITO's own MCP tools, if OpenClaw lists them (as <server>__<tool>), are never offered back to INFINITO (§2, §7).
LOOP_PREFIXES = ("infinito__", "infinito-memory__", "infinito_memory__", "infinitomemory__")
# Out of the box, the bridge may run only read tools (dossier §8: "Perfil de lectura inicial").
DEFAULT_PROFILE = ("read",)


def documented(version: str) -> dict:
    """The documented baseline of one OpenClaw version, as checked in."""
    path = ASSETS / f"openclaw_documented_{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"no documented inventory for OpenClaw {version}: review that release and add {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# Reading the live answers. Their shapes are documented only in part (ADR §4): each reader accepts the documented
# shape and its close variants, and says what it could not read instead of guessing.

SCHEMA_KEYS = ("parameters", "inputSchema", "input_schema", "schema", "argsSchema")


def _list_in(payload: Any, *keys: str) -> List[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in keys:
            if isinstance(payload.get(key), list):
                return payload[key]
    return []


def read_catalog(payload: Any) -> Tuple[List[dict], List[str]]:
    """The tools of a tools.catalog answer: [{name, source, plugin_id, optional, group, schema, description}], and
    notes on what could not be read. Grouped ({groups: [{id, tools: [...]}]}) or flat ({tools: [...]}) both read."""
    notes: List[str] = []
    found: Dict[str, dict] = {}
    groups = _list_in(payload, "groups", "sections")
    flat = _list_in(payload, "tools", "entries", "items")
    pairs: List[Tuple[Optional[str], Any]] = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        label = group.get("id") or group.get("label") or group.get("name")
        for tool in _list_in(group, "tools", "entries", "items"):
            pairs.append((label if isinstance(label, str) else None, tool))
    pairs.extend((None, tool) for tool in flat)
    if not pairs and payload is not None:
        notes.append("tools.catalog: no tools found in the answer's shape")
    for group, tool in pairs:
        if isinstance(tool, str):
            tool = {"name": tool}
        if not isinstance(tool, dict):
            continue
        name = tool.get("name") or tool.get("id") or tool.get("toolName")
        if not isinstance(name, str) or not name:
            notes.append("tools.catalog: an entry without a name was skipped")
            continue
        schema = next((tool[key] for key in SCHEMA_KEYS if isinstance(tool.get(key), dict)), None)
        source = tool.get("source") if tool.get("source") in ("core", "plugin", "channel", "mcp") else None
        plugin_id = tool.get("pluginId") if isinstance(tool.get("pluginId"), str) else None
        entry = found.setdefault(name, {"name": name, "groups": []})
        if group and group not in entry["groups"]:
            entry["groups"].append(group)
        entry["source"] = source or entry.get("source") or ("plugin" if plugin_id else "core")
        if plugin_id:
            entry["plugin_id"] = plugin_id
        if isinstance(tool.get("optional"), bool):
            entry["optional"] = tool["optional"]
        if schema is not None:
            entry["schema"] = schema
        description = tool.get("description")
        if isinstance(description, str):
            entry["description"] = description[:500]
        actions = tool.get("actions")
        if isinstance(actions, list):
            entry["operations"] = sorted(a for a in actions if isinstance(a, str))
    if found and not any("schema" in entry for entry in found.values()):
        notes.append("tools.catalog: no JSON schema in any entry; schemas come from tool_describe or stay unverified")
    return sorted(found.values(), key=lambda entry: entry["name"]), notes


def read_access(payload: Any) -> Dict[str, dict]:
    """What tools.effective says of every tool in that session, by name: {status, reasons}. 2026.12.12 answers it in
    toolAccess.tools ([{id, status: available|excluded|unavailable, reasons: [{kind, label, source}]}]); empty when
    the answer has no such list."""
    access = payload.get("toolAccess") if isinstance(payload, dict) else None
    found: Dict[str, dict] = {}
    for item in _list_in(access, "tools"):
        if not isinstance(item, dict):
            continue
        name = item.get("id") or item.get("name")
        status = item.get("status")
        if not isinstance(name, str) or not name or not isinstance(status, str) or not status:
            continue
        reasons = []
        for reason in item.get("reasons") or []:
            label = (reason.get("label") or reason.get("kind")) if isinstance(reason, dict) else reason
            if isinstance(label, str) and label:
                reasons.append(label[:120])
        found[name] = {"status": status[:40], "reasons": list(dict.fromkeys(reasons))[:8]}
    return found


def read_effective(payload: Any) -> Tuple[List[dict], List[str]]:
    """The preview of one session's tools (tools.effective): [{name, source}] of the tools it offers, and its notices.
    The offered tools are the grouped or flat list (as in tools.catalog) and those toolAccess marks available."""
    tools, _ = read_catalog(payload)
    offered = {tool["name"]: {"name": tool["name"], "source": tool.get("source", "core")} for tool in tools}
    for name, access in read_access(payload).items():
        if access["status"] == "available":
            offered.setdefault(name, {"name": name, "source": "core"})
    notes: List[str] = []
    if not offered and payload is not None:
        notes.append("tools.effective: the session offers no tool, or the answer's shape was not understood")
    for notice in _list_in(payload, "notices", "warnings"):
        code = (notice.get("code") or notice.get("id")) if isinstance(notice, dict) else notice
        if isinstance(code, str):
            notes.append(f"tools.effective notice: {code}")
    return [offered[name] for name in sorted(offered)], notes


def _enabled(item: dict) -> Optional[bool]:
    for key in ("enabled", "active", "loaded"):
        if isinstance(item.get(key), bool):
            return item[key]
    state = item.get("state") or item.get("status") or item.get("runtimeState")
    if isinstance(state, dict):
        state = state.get("state") or state.get("status")
    if isinstance(state, str):
        lowered = state.lower()
        if lowered in ("enabled", "active", "loaded", "running", "ready", "ok"):
            return True
        if lowered in ("disabled", "inactive", "error", "failed", "denied", "blocked"):
            return False
    return None


def read_plugins(payload: Any) -> Dict[str, dict]:
    """Installed plugins by id: {enabled: bool|None, version}."""
    found = {}
    for item in _list_in(payload, "plugins", "entries", "items"):
        if isinstance(item, str):
            item = {"id": item}
        if not isinstance(item, dict):
            continue
        plugin = item.get("id") or item.get("pluginId") or item.get("name")
        if isinstance(plugin, str) and plugin:
            version = item.get("version")
            found[plugin] = {"enabled": _enabled(item), "version": version if isinstance(version, str) else None}
    return found


def read_channels(payload: Any) -> Dict[str, dict]:
    """Channels by id: {configured, connected, accounts} with a count of accounts, never their identifiers."""
    items: List[Tuple[str, Any]] = []
    if isinstance(payload, dict):
        listed = _list_in(payload, "channels", "entries", "items")
        if listed:
            items = [(item.get("id") or item.get("channel") or item.get("channelId"), item)
                     for item in listed if isinstance(item, dict)]
        else:
            source = payload.get("channels") if isinstance(payload.get("channels"), dict) else payload
            items = [(name, value) for name, value in source.items() if isinstance(value, dict)]
    elif isinstance(payload, list):
        items = [(item.get("id") or item.get("channel"), item) for item in payload if isinstance(item, dict)]
    found = {}
    for channel, item in items:
        if not isinstance(channel, str) or not channel:
            continue
        accounts = item.get("accounts")
        count = len(accounts) if isinstance(accounts, (list, dict)) else None
        configured = item.get("configured")
        connected = item.get("connected", item.get("running"))
        found[channel] = {"configured": configured if isinstance(configured, bool) else (count or 0) > 0 or None,
                          "connected": connected if isinstance(connected, bool) else None, "accounts": count}
    return found


def read_models(payload: Any) -> List[dict]:
    found = []
    for item in _list_in(payload, "models", "rows", "items", "entries"):
        if not isinstance(item, dict):
            continue
        model = item.get("id") or item.get("model") or item.get("ref")
        provider = item.get("provider")
        if not isinstance(model, str):
            continue
        entry = {"name": f"{provider}/{model}" if isinstance(provider, str) and "/" not in model else model}
        for key in ("available", "contextWindow", "family"):
            if key in item and isinstance(item[key], (bool, int, str)):
                entry[key] = item[key]
        found.append(entry)
    return sorted(found, key=lambda entry: entry["name"])


def read_nodes(payload: Any) -> List[dict]:
    """Nodes, by a hash of their id (no names: a node's name may be the person's), with platform and what they
    advertise."""
    found = []
    for item in _list_in(payload, "nodes", "items", "entries"):
        if not isinstance(item, dict):
            continue
        node = item.get("nodeId") or item.get("id")
        if not isinstance(node, str):
            continue
        entry = {"name": "node-" + hashlib.sha256(node.encode("utf-8")).hexdigest()[:12]}
        if isinstance(item.get("platform"), str):
            entry["platform"] = item["platform"]
        for key in ("caps", "commands", "capabilities"):
            values = item.get(key)
            if isinstance(values, list):
                entry.setdefault("operations", [])
                entry["operations"] += [value for value in values if isinstance(value, str)]
        if "operations" in entry:
            entry["operations"] = sorted(set(entry["operations"]))
        for key in ("connected", "paired"):
            if isinstance(item.get(key), bool):
                entry[key] = item[key]
        found.append(entry)
    return sorted(found, key=lambda entry: entry["name"])


def read_named(payload: Any, *keys: str) -> List[dict]:
    """Skills or commands: their names and, when said, whether they are eligible or enabled."""
    found = {}
    for item in _list_in(payload, *keys):
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("id") or item.get("command")
        if isinstance(name, str) and name:
            entry = {"name": name}
            for key in ("eligible", "enabled"):
                if isinstance(item.get(key), bool):
                    entry[key] = item[key]
            found[name] = entry
    return sorted(found.values(), key=lambda entry: entry["name"])


# The policy's say on each tool: the bridge's own, before the gateway's.

def tool_policy(name: str, risk: str, *, profile: Iterable[str] = DEFAULT_PROFILE, enabled: Iterable[str] = (),
                http_deny: Iterable[str] = ()) -> Tuple[bool, Optional[str]]:
    """(allowed, reason when not): what the bridge would let the dispatcher run, as configured."""
    if name.startswith(LOOP_PREFIXES):
        return False, "loop: INFINITO's own MCP tools are never offered back to INFINITO"
    if name in NEVER:
        return False, NEVER[name]
    enabled = set(enabled)
    if name in PHASE and name not in enabled:
        return False, f"waits for {PHASE[name]}"
    if name in set(http_deny):
        return False, "gateway: denied over HTTP /tools/invoke by default (gateway.tools.allow exposes it)"
    if name in enabled or risk in set(profile):
        return True, None
    return False, f"requires the owner to enable it (risk {risk}; the profile allows {', '.join(profile) or 'none'})"


def _tool_entry(name: str, *, version: str, documented_tool: Optional[dict], live_tool: Optional[dict],
                live: bool, verified_at: Optional[str], effective: Optional[set], doc: dict,
                profile: Iterable[str], enabled: Iterable[str], installed: Dict[str, dict],
                access: Optional[Dict[str, dict]] = None) -> dict:
    risk = RISK.get(name, "admin")
    base = live_tool or documented_tool or {}
    source = base.get("source", "core")
    plugin_id = base.get("plugin_id")
    schema = live_tool.get("schema") if live_tool else None
    entry: Dict[str, Any] = {
        "id": f"openclaw:tool:{name}", "kind": "tool", "name": name, "provider": PROVIDER,
        "provider_version": version, "source": source, "plugin_id": plugin_id,
        "groups": sorted(set((documented_tool or {}).get("groups", [])) | set((live_tool or {}).get("groups", []))),
        "schema_ref": f"openclaw@{version}#tool/{name}" if schema is not None else None,
        "schema_hash": digest(schema) if schema is not None else None,
        "operations": (live_tool or {}).get("operations", []),
        "required_scopes": ["operator.write"] + (["operator.admin"] if name in doc.get("owner_only", []) else []),
        "risk": risk,
        "requires_confirmation": risk in ("write", "external_effect", "admin"),
        "cost_hint": COST.get(name, "unknown"),
        "documented": documented_tool is not None,
        "last_verified_at": verified_at if live_tool else None,
    }
    if name not in RISK:
        entry["risk_note"] = "not reviewed by INFINITO yet: treated as admin"
    if not live:
        if source == "plugin" and plugin_id:
            entry["status"], entry["reason"] = "unavailable", f"plugin tool: needs the {plugin_id} plugin; " \
                                                              "not checked on a live gateway"
        else:
            entry["status"], entry["reason"] = "unverified", "documented for the pinned version; no live gateway seen"
        return entry
    if live_tool is None:
        if plugin_id and plugin_id not in installed:
            entry["status"], entry["reason"] = "unavailable", f"not installed: plugin {plugin_id}"
        else:
            entry["status"] = "unavailable"
            entry["reason"] = "documented but not in this installation's catalog (profile, plugin or optional tool)"
        return entry
    allowed, why = tool_policy(name, risk, profile=profile, enabled=enabled, http_deny=doc.get("http_default_deny", []))
    if effective is not None:
        entry["in_effective_session"] = name in effective
    if access and name in access:
        # The gateway's own view of this tool in that session, and why: a preview, never a grant.
        entry["session_access"] = access[name]
    if not allowed:
        entry["status"], entry["reason"] = "blocked", why
    elif schema is None:
        entry["status"], entry["reason"] = "unverified", "no JSON schema from the gateway: arguments cannot be checked"
    else:
        entry["status"], entry["reason"] = "available", None
    if documented_tool is None:
        entry["reason"] = (entry["reason"] + "; " if entry["reason"] else "") + "not in the documented baseline"
    return entry


def build(*, version: str, discovery: Optional[dict] = None, profile: Iterable[str] = DEFAULT_PROFILE,
          enabled: Iterable[str] = (), generated_at: Optional[str] = None) -> dict:
    """The inventory: the documented baseline of version, merged with one installation's discovery when given."""
    doc = documented(version)
    when = generated_at or now_iso()
    raw = (discovery or {}).get("raw", {})
    sources = (discovery or {}).get("sources", {})
    hello = (discovery or {}).get("hello")
    notes: List[str] = []
    live = discovery is not None and bool(sources.get("tools_catalog", {}).get("ok"))
    if discovery is not None and not live:
        notes.append("the live tools.catalog did not answer: tools are shown as documented, unverified")
    live_tools: Dict[str, dict] = {}
    if live:
        tools, more = read_catalog(raw.get("tools_catalog"))
        notes += more
        live_tools = {tool["name"]: tool for tool in tools}
    effective = None
    effective_view: List[dict] = []
    access: Dict[str, dict] = {}
    if sources.get("tools_effective", {}).get("ok"):
        effective_view, more = read_effective(raw.get("tools_effective"))
        notes += more
        effective = {tool["name"] for tool in effective_view}
        access = read_access(raw.get("tools_effective"))
    elif sources.get("tools_effective", {}).get("error") == "INVALID_REQUEST":
        notes.append("tools.effective: the gateway does not know that session key (there is no \"main\" until a "
                     "session exists); `python -m infinito3.openclaw_bridge sessions` lists the keys it has")
    installed = read_plugins(raw.get("plugins")) if sources.get("plugins", {}).get("ok") else {}
    documented_tools = {tool["name"]: tool for tool in doc["tools"]}
    entries: List[dict] = []
    for name in sorted(set(documented_tools) | set(live_tools)):
        entries.append(_tool_entry(name, version=version, documented_tool=documented_tools.get(name),
                                   live_tool=live_tools.get(name), live=live, verified_at=when,
                                   effective=effective, doc=doc, profile=profile, enabled=enabled,
                                   installed=installed, access=access))
    plugins_live = sources.get("plugins", {}).get("ok", False)
    documented_plugins = {plugin["id"]: plugin for plugin in doc["plugins"]}
    for plugin_id in sorted(set(documented_plugins) | set(installed)):
        info, state = documented_plugins.get(plugin_id), installed.get(plugin_id)
        entry = {"id": f"openclaw:plugin:{plugin_id}", "kind": "plugin", "name": plugin_id, "provider": PROVIDER,
                 "provider_version": version, "source": "plugin", "plugin_id": plugin_id,
                 "package": (info or {}).get("package"), "distribution": (info or {}).get("distribution"),
                 "category": (info or {}).get("kind", "other"), "risk": "admin", "requires_confirmation": True,
                 "cost_hint": "unknown", "documented": info is not None,
                 "last_verified_at": when if state is not None else None}
        if state is not None:
            if state["enabled"] is False:
                entry["status"], entry["reason"] = "blocked", "installed but disabled or denied in plugins config"
            else:
                entry["status"], entry["reason"] = "configured", None
            if info is None:
                entry["reason"] = "installed, not in the documented inventory: review before use (third party?)"
        elif not plugins_live:
            entry["status"] = "unverified" if (info or {}).get("distribution") == "core" else "unavailable"
            entry["reason"] = ("ships with the core package; not checked on a live gateway"
                               if entry["status"] == "unverified" else "not installed: available for incorporation")
        else:
            entry["status"] = "unavailable"
            entry["reason"] = "not installed: available for incorporation"
        if entry["status"] == "unavailable" and info and info.get("distribution") == "external":
            entry["install"] = f"openclaw plugins install npm:{info['package']}@{version}  (pin the version)"
        entries.append(entry)
    channels_live = read_channels(raw.get("channels")) if sources.get("channels", {}).get("ok") else {}
    channel_ids = {plugin["id"] for plugin in doc["plugins"] if plugin["kind"] == "channel"}
    channel_ids |= set(doc.get("builtin_channels", []))
    for channel in sorted(channel_ids | set(channels_live)):
        state = channels_live.get(channel)
        entry = {"id": f"openclaw:channel:{channel}", "kind": "channel", "name": channel, "provider": PROVIDER,
                 "provider_version": version, "source": "channel",
                 "plugin_id": channel if channel in documented_plugins else None,
                 "operations": [], "risk": "external_effect", "requires_confirmation": True,
                 "cost_hint": "channel_dependent", "documented": channel in channel_ids,
                 "last_verified_at": when if state else None}
        if state:
            entry["accounts"] = state["accounts"]
            entry["connected"] = state["connected"]
            entry["status"] = "configured" if state["configured"] else "discovered"
            entry["reason"] = "receiving and sending are separate permissions (OC-02, OC-06)"
        elif sources.get("channels", {}).get("ok"):
            entry["status"], entry["reason"] = "unavailable", "not configured on this gateway"
        else:
            plugin = documented_plugins.get(channel)
            ships = channel in doc.get("builtin_channels", []) or (plugin or {}).get("distribution") == "core"
            entry["status"] = "unverified" if ships else "unavailable"
            entry["reason"] = ("ships with the core package; not checked on a live gateway" if ships
                               else "not installed: available for incorporation")
        entries.append(entry)
    if sources.get("models", {}).get("ok"):
        for model in read_models(raw.get("models")):
            entries.append({"id": f"openclaw:model:{model['name']}", "kind": "model", "name": model["name"],
                            "provider": PROVIDER, "provider_version": version, "source": "core",
                            "status": "configured" if model.get("available", True) else "unavailable",
                            "reason": "used by OpenClaw's agents; the bridge runs tools, not models"
                            if model.get("available", True) else "the gateway says it is not available",
                            "risk": "external_effect", "requires_confirmation": True, "cost_hint": "model_tokens",
                            "context_window": model.get("contextWindow"), "last_verified_at": when,
                            "documented": False})
    if sources.get("nodes", {}).get("ok"):
        for node in read_nodes(raw.get("nodes")):
            entries.append({"id": f"openclaw:node:{node['name']}", "kind": "node", "name": node["name"],
                            "provider": PROVIDER, "provider_version": version, "source": "node",
                            "platform": node.get("platform"), "operations": node.get("operations", []),
                            "status": "blocked", "reason": "waits for OC-07 (nodes and devices)",
                            "connected": node.get("connected"), "risk": "admin", "requires_confirmation": True,
                            "cost_hint": "unknown", "last_verified_at": when, "documented": False})
    for name, kind, keys in (("skills", "skill", ("skills", "entries", "items")),
                             ("commands", "command", ("commands", "entries", "items"))):
        if sources.get(name, {}).get("ok"):
            for item in read_named(raw.get(name), *keys):
                eligible = item.get("eligible", item.get("enabled"))
                entries.append({"id": f"openclaw:{kind}:{item['name']}", "kind": kind, "name": item["name"],
                                "provider": PROVIDER, "provider_version": version, "source": "core",
                                "status": "discovered" if eligible is not False else "unavailable",
                                "reason": "used by OpenClaw's agents; the bridge does not run it directly"
                                if eligible is not False else "not eligible on this gateway",
                                "risk": "admin", "requires_confirmation": True, "cost_hint": "unknown",
                                "last_verified_at": when, "documented": False})
    entries.sort(key=lambda entry: entry["id"])
    snapshot = {
        "format": FORMAT, "provider": PROVIDER, "pinned_version": version,
        "gateway": hello, "live": live, "generated_at": when,
        "policy": {"profile": sorted(profile), "enabled": sorted(set(enabled))},
        "sources": sources, "notes": sorted(set(notes)), "entries": entries,
        "effective_session": effective_view if effective is not None else None,
        # The live schemas and descriptions, by tool: what the dispatcher checks arguments against (OC-03).
        "schemas": {name: tool["schema"] for name, tool in sorted(live_tools.items()) if "schema" in tool},
        "descriptions": {name: tool["description"] for name, tool in sorted(live_tools.items())
                         if "description" in tool},
        "counts": counts(entries), "digest": digest(entries_for_digest(entries)),
    }
    return snapshot


def entries_for_digest(entries: List[dict]) -> List[dict]:
    """The entries without when they were checked nor one session's view of them, so two snapshots of the same
    installation have the same digest."""
    return [{key: value for key, value in entry.items() if key not in SESSION_ONLY} for entry in entries]


SESSION_ONLY = ("last_verified_at", "in_effective_session", "session_access")


def counts(entries: List[dict]) -> dict:
    by_kind: Dict[str, Dict[str, int]] = {}
    for entry in entries:
        kind = by_kind.setdefault(entry["kind"], {})
        kind[entry["status"]] = kind.get(entry["status"], 0) + 1
    total = len(entries)
    verified = sum(1 for entry in entries if entry.get("last_verified_at"))
    return {"total": total, "verified_live": verified, "by_kind": by_kind,
            "available": sum(1 for entry in entries if entry["status"] == "available")}


DIFF_FIELDS = ("status", "risk", "schema_hash", "source", "plugin_id", "provider_version", "requires_confirmation",
               "reason")


def diff(old: dict, new: dict) -> dict:
    """What changed between two snapshots: entries added, removed, and changed field by field."""
    before = {entry["id"]: entry for entry in old.get("entries", [])}
    after = {entry["id"]: entry for entry in new.get("entries", [])}
    changed = []
    for key in sorted(set(before) & set(after)):
        fields = {name: [before[key].get(name), after[key].get(name)] for name in DIFF_FIELDS
                  if before[key].get(name) != after[key].get(name)}
        if fields:
            changed.append({"id": key, "changes": fields})
    return {"from": {"version": old.get("pinned_version"), "digest": old.get("digest"),
                     "gateway_version": (old.get("gateway") or {}).get("server_version")},
            "to": {"version": new.get("pinned_version"), "digest": new.get("digest"),
                   "gateway_version": (new.get("gateway") or {}).get("server_version")},
            "added": sorted(set(after) - set(before)), "removed": sorted(set(before) - set(after)),
            "changed": changed}


def gaps(snapshot: dict) -> dict:
    """Every entry that cannot be run, grouped by why: the gap report (dossier §10.1)."""
    report: Dict[str, List[str]] = {}
    for entry in snapshot.get("entries", []):
        if entry["status"] == "available":
            continue
        reason = entry.get("reason") or entry["status"]
        report.setdefault(f"{entry['status']}: {reason}", []).append(entry["id"])
    return {"total": len(snapshot.get("entries", [])), "available": snapshot.get("counts", {}).get("available", 0),
            "groups": [{"why": why, "count": len(ids), "ids": sorted(ids)} for why, ids in sorted(report.items())]}


def save(snapshot: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def load(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path} is not an OpenClaw inventory snapshot ({FORMAT})")
    return data
