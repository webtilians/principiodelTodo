"""DEV only: compare positional vs emission-time clock metadata on pinned OC-02.
Python path: src of commit 55d810da999c119127232fcfc17a66920f764c44.
Uses actual _parts, _pieces, _events and legacy validity; does not change installed code or read real messages.
"""
import inspect
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from infinito3 import openclaw_inbox as ib, remote_device_chat as chat

TZ = ZoneInfo("Europe/Madrid")
def instrumented_parts():
    source = inspect.getsource(ib._parts)
    edits = (
        ('"text": pieces[0]','"text": pieces[0], "_test_row": message["_test_row"]'),
        ('"text": piece}', '"text": piece, "_test_row": message["_test_row"]}')
    )
    for before, after in edits:
        assert source.count(before)==1
        source = source.replace(before,after)
    ns = dict(ib.__dict__)
    exec(source,ns)
    return ns["_parts"]

def run():
    base = int(datetime(2026,12,18,23,59,tzinfo=TZ).timestamp()*1000)
    # Same text/name on either side of midnight; invisible media creates an independent index skew.
    # A long text emits continuations which do not themselves count as a new message.
    text = [None,"Mañana","Mañana","L " * 1580,None,"Confirmo","Otra nota"]
    clock = ["received","hook","received","hook","hook","hook","received"]
    ms = [base+30000*i for i in range(len(text))]
    rows = []
    for i, t in enumerate(text):
        raw = dict(v=1,channel="whatsapp",direction="received",message_id="test-"+str(i),
                   conversation_id="fixture",account_id="fixture-account",timestamp=ms[i],
                   sender_name="Alex",text=t,media=["image"] if t is None else [])
        record = ib.normalize(raw,salt=b"fictional-only",now=ms[-1]/1000+120)
        record["_test_row"] = i
        rows.append(record)
    [ep] = ib._episodes(rows)
    events = ib._events(ep,"fixture-device",texts=True,zone=TZ)
    actual = ib._parts(ep["messages"],True)
    with_metadata = instrumented_parts()(ep["messages"],True)
    expected_rows = [i for i,t in enumerate(text) if t for _ in ib._pieces(rows[i]["sender"], rows[i]["text"])]
    seen, index_matches, present, text_matches, wrong_text, continuation = [],0,0,0,0,0
    sidecar = {}
    seen_text = {}
    for i, t in enumerate(text):
        if t:
            for fragment in ib._pieces(rows[i]["sender"],rows[i]["text"]):
                seen_text.setdefault((rows[i]["sender"],fragment),set()).add(i)
    for n,(p,m,e) in enumerate(zip(actual,with_metadata,events,strict=True),start=1):
        wire = e["payload"]
        start,end = (datetime.fromisoformat(e[key]) for key in ("observed_from","observed_to"))
        assert wire["texts"] == p["said"] and chat.read(wire,start,end) is not None
        stripped = [{k:v for k,v in quote.items() if k != "_test_row"} for quote in m["said"]]
        assert stripped == p["said"] and {k:v for k,v in m.items() if k!="said"}=={k:v for k,v in p.items() if k!="said"}
        for ix, quote in enumerate(m["said"]):
            i = quote["_test_row"]
            seen.append(i)
            guessed = p["messages"][ix]["_test_row"] if ix<len(p["messages"]) else None
            present += guessed is not None
            index_matches += guessed == i
            hits = seen_text[(quote["from"],quote["text"])]
            guess_text = next(iter(hits)) if len(hits)==1 else None
            text_matches += guess_text==i
            wrong_text += guess_text is not None and guess_text!=i
            continuation += int(p["continued"] and ix==0)
            sidecar[(n,ix)] = (clock[i], datetime.fromtimestamp(rows[i]["at"],TZ).date().isoformat() if clock[i]=="hook" else None)
    assert seen == expected_rows and len(set(expected_rows))==5 and len(events)>2 and continuation>=2
    assert len(sidecar)==len(expected_rows) and present>index_matches
    assert [sidecar[key] for key in sorted(sidecar)] == [(clock[i],datetime.fromtimestamp(ms[i]/1000,TZ).date().isoformat() if clock[i]=="hook" else None) for i in expected_rows]
    assert text_matches<len(seen) and wrong_text==0
    hidden = ib._events(ep,"fixture-device",texts=False,zone=TZ)
    assert len(hidden)==1 and hidden[0]["payload"]["texts"]==[]
    return {"parts":len(events),"quotes":len(seen),"continuation_first_quotes":continuation,
            "position_correct":index_matches,"position_wrong":present-index_matches,"position_missing":len(seen)-present,
            "unique_text_correct":text_matches,"unique_text_pending":len(seen)-text_matches,
            "emission_correct":len(sidecar),"legacy_accepted":len(events),"text_disabled_quotes":0}
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
