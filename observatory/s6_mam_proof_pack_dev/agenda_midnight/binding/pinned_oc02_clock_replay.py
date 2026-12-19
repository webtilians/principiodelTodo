"""DEV only; use src from 55d810da999c119127232fcfc17a66920f764c44.
Run: PYTHONPATH=<pinned-src> python pinned_oc02_clock_replay.py
The sealed object here is a plain structured comparison, not a signature.
"""
from datetime import datetime
import json
from zoneinfo import ZoneInfo
from infinito3 import openclaw_inbox as ib, remote_device_chat as chat

TZ = ZoneInfo("Europe/Madrid")
def ts(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=TZ).timestamp()*1000)
BEFORE, AFTER = ts("2026-12-18T23:59:30"), ts("2026-12-19T00:00:30")
def raw(mid=BEFORE, first="inicio", text="Mañana", receipt="hook", edit=None, clip=False):
    a = [(0,ts("2026-12-18T23:59:00"),first,"hook","message",0),
         (1,mid,text,receipt,"message",0),
         (2,ts("2026-12-19T00:01:00"),"fin","hook","message",0)]
    if edit:
        a.append((1,ts("2026-12-19T00:02:00"),edit,"hook","edit",1))
    if clip:
        a.append((1,ts("2026-12-19T00:02:00"),None,"hook","delete",1))
    return a
def emit(spec, without_sidecar=False, device="dev"):
    now = max(x[1] for x in spec)/1000+120
    rows = [ib.normalize(dict(v=1,channel="whatsapp",direction="received",message_id=str(i),
                    conversation_id="fixture",account_id="fixture",timestamp=at,text=txt,
                    type=kind,version=ver,sender_name="Alex",media=["image"] if txt is None else []),
                    salt=b"fictional-only",now=now) for i,at,txt,_,kind,ver in spec]
    [ep] = ib._episodes(sorted(rows,key=lambda a:a["at"]))
    parts = ib._events(ep,device,texts=True,zone=TZ)
    for p in parts:
        start,end = [datetime.fromisoformat(p[k]) for k in ("observed_from","observed_to")]
        assert chat.read(p["payload"],start,end) is not None
    target = rows[1]["message"]
    active = next(x for x in ep["messages"] if x["message"]==target)
    # This one claim must be unique for the fixture; no guessed matching in production.
    candidates = [(part_i,quote_i) for part_i,p in enumerate(parts) for quote_i,q in enumerate(p["payload"]["texts"])
                  if active.get("text") and q["text"]==active["text"]]
    if len(candidates)==0 or without_sidecar:
        return parts,None
    assert len(candidates)==1
    marker=spec[1][3]
    day=datetime.fromtimestamp(active["at"],TZ).date().isoformat() if marker=="hook" else None
    return parts,(candidates[0],marker,day)

def run():
    old, meta = emit(raw())
    assert len(old)==1 and meta==((0,1),"hook","2026-12-18")
    checks=[("repeat",raw(),False,"dev",True),
            ("different device",raw(),False,"other",False),
            ("edit",raw(edit="Pasado mañana"),False,"dev",False),
            ("delete",raw(clip=True),False,"dev",False),
            ("repartition",raw(first="L "*1500),False,"dev",False),
            ("same id new text",raw(text="Pasado mañana"),False,"dev",False),
            ("same bytes day changed",raw(mid=AFTER),False,"dev",False),
            ("same bytes source changed",raw(receipt="receipt"),False,"dev",False),
            ("same bytes provenance absent",raw(),True,"dev",False)]
    group=[0,0,0,0]
    bad=[0,0,0,0]
    for name,args,absent,device,expected in checks:
        current, current_meta=emit(args,absent,device)
        candidate=(len(current)>meta[0][0] and len(current[meta[0][0]]["payload"]["texts"])>meta[0][1])
        ids=lambda a: [item["event_id"] for item in a]
        predicates=[candidate,candidate and ids(old)==ids(current),candidate and old==current,
                    candidate and old==current and current_meta==meta]
        if name=="repartition":
            assert len(current)>len(old)
        if name in ["same bytes day changed","same bytes source changed","same bytes provenance absent"]:
            assert old==current and current_meta!=meta
        if name=="same id new text":
            assert ids(old)==ids(current) and old!=current
        assert predicates[-1]==expected,(name,predicates)
        for i,p in enumerate(predicates):
            group[i]+=int(p==expected)
            bad[i]+=int(p and not expected)
    return dict(cases=len(checks),correct=group,stale_reused=bad,
                arms=["position","event IDs","exact legacy fields","exact legacy and current provenance"])
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
