"""DEV only: pinned Device API handler with an in-memory registry and memory spy.
Run with src of 55d810da999c119127232fcfc17a66920f764c44 on PYTHONPATH.
No HTTP, persistence, real users, or credentials.
"""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from infinito3 import remote_device_api as api

class Memory:
    def __init__(self):
        self.rows=[]
        self.store=SimpleNamespace(all=lambda: self.rows)
    def remember(self,text,kind,source,project,said_at,device,**extra):
        i="test-memory-"+str(len(self.rows)+1)
        self.rows.append(SimpleNamespace(id=i,text=text,metadata=extra))
        return f"Remembered as {i}."

def run():
    reg=api._empty()
    memory=Memory()
    pace=SimpleNamespace(chat=SimpleNamespace(allow=lambda _: True))
    now=datetime.fromisoformat("2026-12-19T00:03:00+01:00").timestamp()
    baseline={"v":1,"event_id":"fixture-event-1","device_id":"fixture-device","capability":"chat.messages",
              "type":"episode","origin":"observed","observed_from":"2026-12-18T23:59:00+01:00",
              "observed_to":"2026-12-19T00:01:00+01:00","payload":{"channel":"whatsapp","group":False,
              "received":1,"sent":0,"texts":[{"from":"Alex","text":"Mañana"}]}}
    def send(event, scopes=("infinito:device:chat.messages",)):
        return api.handle(folder=Path("/unused-test-registry"),key=b"test",account="fixture",
                          client_id="fixture-device-client",device="fixture",scopes=scopes,
                          raw=json.dumps(event).encode(),lang="es",pace=pace,use=lambda fn:fn(memory),now=now)[:2]
    def check(event,status,error=None,**opts):
        code,result=send(event,**opts)
        assert code==status and (not error or result["error"]==error),(code,result)
        return result
    with patch.object(api,"_read",side_effect=lambda *a:deepcopy(reg)), patch.object(
            api,"_write",side_effect=lambda *a:reg.update(deepcopy(a[-1]))):
        original=check(baseline,200)
        for k in ("edit","delete"):
            check(dict(baseline,type=k),400,"bad_event")
        newer=deepcopy(baseline)
        newer["payload"]["texts"][0]["text"]="Pasado mañana"
        duplicate=check(newer,200)
        assert duplicate["duplicate"] and duplicate["memory_id"]==original["memory_id"] and len(memory.rows)==1
        check(dict(newer,event_id="fixture-event-bad"),403,"not_declared",scopes=())
        added=check(dict(newer,event_id="fixture-event-2"),200)
        assert added["memory_id"]!=original["memory_id"] and len(memory.rows)==2
        assert "Mañana" in memory.rows[0].text and "Pasado mañana" in memory.rows[1].text
        embedded=deepcopy(newer)
        embedded["event_id"]="fixture-event-3"
        embedded["payload"]["texts"][0]["clock"]="2026-12-18"
        check(embedded,400,"bad_payload")
        carrier=dict(newer,event_id="fixture-event-4",quote_clock={"0":"fixture-marker-not-for-memory"})
        check(carrier,200)
        assert len(memory.rows)==3 and memory.rows[1].text==memory.rows[2].text
        assert all(set(row.metadata)=={"origin","event"} for row in memory.rows)
    return dict(cases=8,late_edit_delete_rejected=True,same_id_returns_original=True,
                new_episode_appends=True,quote_extra_rejected=True,envelope_extra_ignored=True)
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
