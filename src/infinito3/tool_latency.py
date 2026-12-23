"""Metadata-only timings for MCP calls, sent to stderr (never the stdio protocol).

The timer covers middleware/handler execution, including internal waiting, but
not OAuth, network travel or serialization outside call_next. No arguments,
results, exception messages, identities or URLs enter the log.
"""
import asyncio
import json
import os
import sys
import time

PREFIX = "infinito_tool_latency "
# Fixed labels prevent an unrecognized client-supplied tool name becoming log data.
KNOWN_TOOLS = frozenset("""
briefing cognition_decisions cognition_follow_ups cognition_profile
cognition_profile_report cognition_report company_list_orgs company_list_spaces
company_recall company_remember device_timeline forget get_memory guideline_propose
health_samples health_types list_memories list_memories_page memory_page overview
people_create people_search people_tag_photo photo_fetch photo_release photo_request
photo_request_status photo_save photo_search photo_show recall reflection_add
reflection_context reflection_due reflection_history reflection_list remember
remember_many shared_memories task_done task_list task_propose task_return task_take
rp_create_game rp_get_context rp_resolve_turn rp_library rp_page rp_show_image rp_map_create rp_map_get rp_map_update rp_map_render rp_roll_request rp_roll
vault_add vault_delete vault_list vault_reveal vault_status vault_unlock vault_lock
social file_ref_put file_ref_get file_ref_forget worker_propose worker_delegate
worker_recommend capabilities_list capabilities_describe capabilities_invoke
""".split())
SURFACES = frozenset({"remote", "google", "local"})
OUTCOMES = frozenset({"returned", "mcp_error", "exception", "cancelled"})


def install(server, surface):
    """Enable by default. INFINITO_TOOL_TIMING=off turns off instrumentation."""
    if os.environ.get("INFINITO_TOOL_TIMING", "on").strip().lower() not in {"off", "0", "no", "false"}:
        server.middleware.append(ToolTiming(surface))


def _emit(row):
    # Observability must not change the result of a tool, even if stderr is broken.
    try:
        print(PREFIX + json.dumps(row, separators=(",", ":")), file=sys.stderr, flush=True)
    except Exception:
        pass


class ToolTiming:
    def __init__(self, surface):
        if surface not in SURFACES:
            raise ValueError("Unknown timing surface")
        self.surface = surface

    async def __call__(self, ctx, call_next):
        if ctx.method != "tools/call":
            return await call_next(ctx)
        name = (ctx.params or {}).get("name")
        tool = name if isinstance(name, str) and name in KNOWN_TOOLS else "unknown"
        start = time.perf_counter_ns()
        outcome = "exception"
        try:
            result = await call_next(ctx)
            error = (result.get("isError") or result.get("is_error")) if isinstance(result, dict) else (
                getattr(result, "is_error", False) or getattr(result, "isError", False))
            outcome = "mcp_error" if error else "returned"
            return result
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            _emit({"v": 1, "surface": self.surface, "tool": tool, "outcome": outcome,
                   "duration_ms": round((time.perf_counter_ns() - start) / 1_000_000, 3)})
