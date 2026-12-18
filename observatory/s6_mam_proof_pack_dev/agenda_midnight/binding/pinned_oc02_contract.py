# # DEV — preserve what the captured WhatsApp schema can actually prove
# Precommitted 2026-12-19, Europe/Madrid. Load pinned INFINITO Python code at 55d810d in a temporary local package, without initializing the application or using network/personal data. Compare pairs of fictional events that differ in the message's local civil day or intended reply target. Check the producer, accepted payload and rendered memory byte-for-byte; compare single-day, quoted-author and media controls. If all visible values are identical while the tested interpretation differs, downstream must report unknown. Also check how current schema handles extra per-quote fields, without changing production. No probe against any live system; strictly functional contract.
# Ran the eight pinned module sources in an empty temporary package using Python.
# For a source checkout at 55d810d, use its src on PYTHONPATH and this file as the entry point.
# Source paths: openclaw_inbox, remote_device_chat, remote_device_pc, remote_device_phone,
# remote_devices, remote_locks, safety, and types. No service initialized.
# Evidence: both cross-midnight histories produce exactly the same event, accepted payload,
# and sentence, though the middle message has a different local date. An illustrative
# reply_to input remains identical on normalization; this does not assert a provider
# emits that field. Validator only accepts {from,text} per quote (extra keys rejected).
# Changing the actual text is visible; one-day and media controls pass. Do not recover
# fields from a collapsed event or infer deployed versions from this source snapshot.

import json
from datetime import datetime
from zoneinfo import ZoneInfo
from infinito3 import openclaw_inbox as ib, remote_device_chat as chat

tz = ZoneInfo("Europe/Madrid")
day1, day2 = "2026-12-17", "2026-12-18"
def raw(i, day, hh, msg, **options):
    dt = datetime.fromisoformat(day + "T" + hh).replace(tzinfo=tz)
    return dict(v=1,channel="whatsapp",direction="received",message_id="F"+str(i),conversation_id="fictional",
                account_id="fictional-local",timestamp=int(dt.timestamp()*1000),sender_name="Operador",
                chat_title="Equipo ficticio",text=msg,**options)
def export(rows):
    assert len(rows)==3
    now=max(r["timestamp"] for r in rows)/1000+120
    normalized=[ib.normalize(r,salt=b"fictional-only",now=now) for r in rows]
    episodes=ib._episodes(sorted(normalized,key=lambda r:r["at"]))
    assert len(episodes)==1
    [event]=ib._events(episodes[0],"fictitious-device",texts=True,zone=tz)
    start=datetime.fromisoformat(event["observed_from"]); end=datetime.fromisoformat(event["observed_to"])
    accepted=chat.read(event["payload"],start,end)
    assert accepted is not None
    return normalized,event,accepted,chat.sentence("es",accepted,start,end,60)
def rows(mid_day=day1,mid_time="23:59:30",reply="F0",text="Mañana reviso la puerta."):
    return [raw(0,day1,"23:59:00","Primero hablamos del portón."),
            raw(1,mid_day,mid_time,text,reply_to=reply),
            raw(2,day2,"00:01:00","Ahora anoto el turno.")]
def main():
    before=export(rows())
    after=export(rows(day2,"00:00:30"))
    flip_reply=export(rows(reply="F2"))
    changed_text=export(rows(text="Pasado mañana reviso la puerta."))
    assert before[0][1]["at"] != after[0][1]["at"]
    assert before[1:]==after[1:], "timestamps preserved"
    assert before[0]==flip_reply[0] and before[1:]==flip_reply[1:], "reply link preserved"
    assert before[3]!=changed_text[3], "quoted text not preserved"
    payload=dict(before[1]["payload"])
    observed=payload["texts"]
    start=datetime.fromisoformat(before[1]["observed_from"]); end=datetime.fromisoformat(before[1]["observed_to"])
    rejected={}
    for k,data in (("at",before[0][1]["at"]),("reply_to","F0"),("message_id","F1")):
        variation=[dict(r) for r in observed]
        variation[1][k]=data
        rejected[k]=chat.read(dict(payload,texts=variation),start,end) is None
    assert all(rejected.values())
    today=export([raw(0,day2,"11:00:00","A"),raw(1,day2,"11:00:30","Mañana"),raw(2,day2,"11:01:00","B",media=["image"])])
    assert datetime.fromisoformat(today[1]["observed_from"]).date()==datetime.fromisoformat(today[1]["observed_to"]).date()
    assert today[1]["payload"]["media"]["image"]==1
    print(json.dumps({"identical_cross_midnight_event_payload_and_render":True,
                      "identical_reply_normalization_payload_and_render":True,
                      "payload_rejects_extra_per_quote_fields":rejected,
                      "changed_text_remains_visible":True,
                      "single_day_and_media_visible":True},sort_keys=True))
if __name__=="__main__":
    main()
