// DEV, fictional input. "Mañana" is preclassified; not a natural-language or live-provider test.
// Single explicit zone for the test. A hook-provided instant is not proof of end-to-end authorship.
// Re-run from repo root: node observatory/s6_mam_proof_pack_dev/agenda_midnight/binding/pinned_oc02_clock_envelope.mjs
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
const ref = "55d810da999c119127232fcfc17a66920f764c44";
const path = "integrations/openclaw/plugins/infinito-collector/collector.js";
assert.equal(execFileSync("git", ["rev-parse",ref+":"+path], {encoding:"utf8"}).trim(),"1c881d97682a274b567dbe311a3b79f5b3550292");
const source = execFileSync("git",["show",ref+":"+path]);
const collector = await import("data:text/javascript;base64,"+source.toString("base64"));

function replay({ toInboxEvent, millis }) {
  const offsetISO = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?(?:Z|[+-]\d{2}:\d{2})$/;
  function qualified(v) {
    if (typeof v === "number") return Number.isSafeInteger(v) && v > 0;
    if (typeof v !== "string" || !offsetISO.test(v)) return false;
    const day = Date.parse(v.slice(0,10)+"T00:00:00Z");
    return Number.isFinite(day) && new Date(day).toISOString().slice(0,10) === v.slice(0,10)
      && +v.slice(11,13)<24 && Number.isFinite(Date.parse(v));
  }
  const clockValue = (...a) => a.find(v=>v!==undefined && v!==null && v!=="");
  function envelope(event, ctx, config, receipt) {
    const legacy = toInboxEvent(event,ctx,config,receipt);
    if (!legacy) return null;
    const selected = clockValue(event.timestamp,event.metadata?.timestamp);
    // Keep the legacy payload unchanged. Receipt/fallback never acquires the meaning of written time.
    const clock = qualified(selected) && millis(selected) === legacy.timestamp ? "hook_with_instant" :
      selected === undefined ? "missing" : "unqualified";
    return {legacy, clock};
  }
  const zone = "Europe/Madrid";
  const fmt = new Intl.DateTimeFormat("sv-SE",{timeZone:zone,year:"numeric",month:"2-digit",day:"2-digit"});
  function tomorrow(at) {
    const day = Date.parse(fmt.format(at)+"T00:00:00Z");
    return new Date(day+86400000).toISOString().slice(0,10);
  }
  const received = Date.parse("2026-12-18T23:03:00Z");
  const ctx = { channelId:"whatsapp", accountId:"test", conversationId:"test@g.us" };
  const config = { channels:new Set(["whatsapp"]), texts:true };
  const cases = [
    ["explicit before", "2026-12-18T23:58:00+01:00", undefined, "2026-12-19"],
    ["explicit after", "2026-12-19T00:03:00+01:00", undefined, "2026-12-20"],
    ["seconds before", 1797634680, undefined, "2026-12-19"],
    ["milliseconds after", received, undefined, "2026-12-20"],
    ["metadata before", undefined, "2026-12-18T22:58:00Z", "2026-12-19"],
    ["metadata after", null, received, "2026-12-20"],
    ["missing", undefined, undefined, "pending"],
    ["invalid", "not-a-date", undefined, "pending"],
    ["offset missing", "2026-12-18T22:59:00", undefined, "pending"],
    ["impossible civil date", "2026-02-30T12:00:00Z", undefined, "pending"],
    ["rolled day", "2026-12-18T24:00:00Z", undefined, "pending"],
    ["invalid primary with valid secondary", "junk", "2026-12-18T22:58:00Z", "pending"],
    ["zero is not a supplied instant", 0, undefined, "pending"],
  ];
  let legacy=0, guarded=0, wrongDefiniteLegacy=0, wrongDefiniteGuarded=0;
  for (const [label,timestamp,secondary,expected] of cases) {
    const event={messageId:"fake",content:"Mañana",timestamp,metadata:{timestamp:secondary}};
    const pair=envelope(event,ctx,config,received);
    if (JSON.stringify(pair.legacy)!==JSON.stringify(toInboxEvent(event,ctx,config,received))) throw Error("legacy changed: "+label);
    const a=tomorrow(pair.legacy.timestamp);
    const b=pair.clock==="hook_with_instant" ? a : "pending";
    legacy+=+(a===expected); guarded+=+(b===expected);
    wrongDefiniteLegacy+=+(a!==expected&&a!=="pending"); wrongDefiniteGuarded+=+(b!==expected&&b!=="pending");
    if (b!==expected) throw Error(label+": "+b+" expected "+expected);
  }
  return {cases:cases.length,legacy,guarded,wrongDefiniteLegacy,wrongDefiniteGuarded};
}

console.log(JSON.stringify(replay(collector),null,2));
