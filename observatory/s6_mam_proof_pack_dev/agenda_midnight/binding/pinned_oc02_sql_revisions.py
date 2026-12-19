"""DEV only: exercise the pinned OC-02 producer including its real SQLite inbox.
Run against src from 55d810da999c119127232fcfc17a66920f764c44.
No real data, account, gateway, HTTP or product database.
"""
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo
from infinito3 import openclaw_inbox as ib, remote_device_chat as chat

TZ = ZoneInfo("Europe/Madrid")
def ts(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=TZ).timestamp()*1000)
BEFORE, AFTER = ts("2026-12-18T23:59:30"), ts("2026-12-19T00:00:30")
NOW=ts("2026-12-19T00:03:00")/1000
def row(i, text, at=BEFORE, typ="message", ver=0):
    return dict(v=1,channel="whatsapp",account_id="fictional",conversation_id="fixture",
                message_id=str(i),direction="received",sender_name="Alex",timestamp=at,text=text,type=typ,version=ver)
def box(path):
    return ib.Inbox(Path(path))
def emit(inbox, n=NOW):
    events=inbox.take_closed("fixture-device", n, texts=True, zone=TZ, flush=True)
    for e in events:
        start,end=[datetime.fromisoformat(e[k]) for k in ("observed_from","observed_to")]
        assert chat.read(e["payload"],start,end) is not None
    return events
def contents(events):
    return [q["text"] for e in events for q in e["payload"]["texts"]]
def original():
    return [row(0,"Inicio",ts("2026-12-18T23:59:00")),row(1,"Mañana"),
            row(2,"Fin",ts("2026-12-19T00:01:00"))]
def outcome(first, second, path):
    inbox=box(path)
    assert inbox.accept([first],NOW)["accepted"]==1
    assert inbox.accept([second],NOW+1)=={"accepted":0,"duplicates":1,"refused":[]}
    [e]=emit(inbox,NOW+2)
    assert box(path).accept([second],NOW+3)["duplicates"]==1 and not emit(box(path),NOW+4)
    return contents([e])[0],e["observed_from"]

def run():
    with TemporaryDirectory() as root:
        path=Path(root)
        a,b=row(1,"Mañana",BEFORE),row(1,"Pasado mañana",AFTER)
        assert outcome(a,b,path/"a")==("Mañana","2026-12-18T23:59:30+01:00")
        assert outcome(b,a,path/"b")==("Pasado mañana","2026-12-19T00:00:30+01:00")
        reports={}
        for op,replacement in [("edit","Pasado mañana"),("delete",None)]:
            op_row=row(1,replacement,ts("2026-12-19T00:02:00"),op,1)
            for timing in ("before","after"):
                folder=path/(op+timing)
                inbox=box(folder)
                assert inbox.accept(original(),NOW)["accepted"]==3
                already=emit(inbox,NOW+1) if timing=="after" else []
                assert box(folder).accept([op_row],NOW+2)=={"accepted":1,"duplicates":0,"refused":[]}
                output=emit(box(folder),NOW+3)
                after_retry=box(folder).accept([op_row],NOW+4)
                assert after_retry=={"accepted":0,"duplicates":1,"refused":[]}
                assert not emit(box(folder),NOW+5)
                reports[op+timing]={"prior":contents(already),"new":contents(output),
                                    "new_events":len(output),"accepted_operation":True}
        assert reports["editbefore"]["new"]==["Inicio","Pasado mañana","Fin"]
        assert reports["deletebefore"]["new"]==["Inicio","Fin"]
        for k in ("editafter","deleteafter"):
            assert reports[k]["prior"]==["Inicio","Mañana","Fin"]
            assert reports[k]["new_events"]==0
        return dict(first_observation_wins_in_both_arrival_orders=True,cases=6,operations=reports)
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,ensure_ascii=False))
