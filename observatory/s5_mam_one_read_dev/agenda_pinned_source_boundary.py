"""DEV pinned replay. Inputs: src directory of ref 55d810d.
Use real OC-02 normalizer/episode serializer, chat/PC decoders and server save
dispatch. No remote handle, storage, notifications, network or secret filtering.
"""
import ast
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
import types
from typing import Callable, Dict, Optional, Tuple


def replay(src):
    package = types.ModuleType("pinned")
    package.__path__ = [str(src)]
    sys.modules["pinned"] = package

    def unexpected(*args, **kwargs):
        raise AssertionError("out-of-scope operation")

    for name, members in {
        "remote_devices": {"_lasting": unexpected},
        "remote_device_phone": {"GAP_SECONDS": 180, "SPAN_SECONDS": 1800,
                                "MAX_COUNT": 20, "looks_secret": lambda s: False},
    }.items():
        m = types.ModuleType("pinned." + name)
        vars(m).update(members)
        sys.modules[m.__name__] = m
    from pinned import openclaw_inbox as inbox, remote_device_chat, remote_device_pc
    tree = ast.parse((src/"remote_device_api.py").read_text())
    functions = {"_act", "_source", "_kept_as", "_saved"}
    constants = {"TEXT", "REMEMBERED", "ALREADY"}
    nodes = [n for n in tree.body if
             (isinstance(n, ast.FunctionDef) and n.name in functions) or
             (isinstance(n, ast.Assign) and any(
                 isinstance(t, ast.Name) and t.id in constants for t in n.targets))]
    env = dict(globals(), remote_device_chat=remote_device_chat,
               remote_device_pc=remote_device_pc,
               remote_device_phone=sys.modules["pinned.remote_device_phone"])
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"pinned_dispatch","exec"),env)
    now = datetime(2026,1,1,tzinfo=timezone.utc)
    rows = []
    memory = types.SimpleNamespace(store=types.SimpleNamespace(all=lambda:[]))
    def remember(*a, **k):
        rows.append((a,k))
        return f"Remembered as row{len(rows)}."
    memory.remember = remember
    allowed = types.SimpleNamespace(allow=lambda _: True)
    pace = types.SimpleNamespace(chat=allowed,notifications=allowed)

    def save(event):
        begin = datetime.fromisoformat(event["observed_from"])
        end = datetime.fromisoformat(event["observed_to"])
        event = dict(event, **{"from":begin,"to":end,"offset":0})
        env["_act"](event,digest=event["event_id"], client_id="fixture",folder=src,key=b"unused",
                    account="fixture",device="mock-pc",lang="es",pace=pace,
                    use=lambda action: action(memory),now=now.timestamp())

    events, threads = [], []
    for i, thread in enumerate(("one","two","one")):
        raw = dict(v=1,channel="whatsapp",direction="received", timestamp=now.timestamp()*1000,
                   message_id=f"msg{i}",conversation_id=thread, sender_name="Alex",
                   chat_title="Equipo",is_group=True,text="Al final no voy")
        entry = inbox.normalize(raw,salt=b"synthetic-only",now=now.timestamp())
        threads.append(entry["conversation"])
        event, = inbox._events(dict(messages=[entry],all=[entry],first=entry["at"],
                                    last=entry["at"]),"mock-pc",texts=True,zone=timezone.utc)
        events.append(event)
        save(event)
    save(dict(events[0],capability="pc.notifications",event_id="mock-notification",
              payload=dict(app="Claude",title="Piloto de prueba",category="other",
                           count=1,texts=["Al final no voy"])))
    assert threads[0] == threads[2] != threads[1]
    assert len({ev["event_id"] for ev in events}) == 3
    assert all(ev["payload"] == events[0]["payload"] for ev in events)
    # Humans can recognize the channel class; no stable conversation key is
    # forwarded, even for the same display title in two different groups.
    assert rows[0][0] == rows[1][0] == rows[2][0]
    assert "OpenClaw" in rows[0][0][2] and "notificaciones del PC" in rows[3][0][2]
    assert all(set(kwargs)=={"origin","event"} for _, kwargs in rows)
    assert all(kwargs["origin"]=="observed" for _,kwargs in rows)
    print(json.dumps({"written_to_mock":len(rows), "local_distinct_threads":len(set(threads)),
                      "equal_chat_payloads":len(events),"distinct_chat_events":3,
                      "different_source_strings":True,"structured_scope_forwarded":False}))


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve())
