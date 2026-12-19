// AMS DEV: actual pinned OC-02 producer; no network, accounts or real credentials.
// 55d810da999c119127232fcfc17a66920f764c44, collector.js blob 1c881d97682a274b567dbe311a3b79f5b3550292.
// Run: node ams_oc02_write_replay_transport.mjs /path/to/pinned/collector.js
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const bytes=readFileSync(process.argv[2]);
const {createCollector,TOKEN_ENV}=await import("data:text/javascript;base64,"+bytes.toString("base64"));
const epoch=Date.parse("2026-12-19T00:00:00Z");
const fixtures=["café","á 🚵","x  y","a\nb","comilla \"","barra \\","niño","Málaga","A\tB","revisión","a?","pending"];
const totals={same_body_on_retry:0,same_event_on_batch_growth:0,batch_changed_on_growth:0,
              repeated_hook_known_time_exact:0,repeated_hook_missing_time_changed:0,
              real_text_changes_visible:0};
for (const [i,text] of fixtures.entries()) {
  let now=epoch+i*10000, ready=false;
  const wires=[];
  const c=createCollector({texts:true},{
    env:{[TOKEN_ENV]:"fixture-placeholder-"+"x".repeat(12)},now:()=>now,
    fetch:async (_url,request)=>{wires.push(request.body);return {ok:ready,status:ready?200:503}},
    log:{warn(){}}
  });
  const ctx={channelId:"whatsapp",accountId:"fixture",conversationId:"fixture@g.us"};
  const original={messageId:"same",timestamp:now,content:text,metadata:{senderName:"Alex"}};
  const get=(wire,id)=>JSON.parse(wire).events.find(e=>e.message_id===id);
  c.received(original,ctx);
  assert.equal(await c.flush(),false);
  const initial=wires.at(-1),first=get(initial,"same");
  assert.ok(first&&first.text?.includes(text));
  now+=2000;
  assert.equal(await c.flush(),false);
  assert.equal(wires.at(-1),initial);
  totals.same_body_on_retry++;
  // Rebatching changes the envelope, not the queued event.
  ready=true;
  c.received({messageId:"second",timestamp:now,content:"other event"},ctx);
  assert.equal(await c.flush(),true);
  const expanded=wires.at(-1);
  assert.notEqual(expanded,initial);
  const rebatched=get(expanded,"same");
  assert.deepEqual(rebatched,first);
  assert.equal(JSON.stringify(rebatched),JSON.stringify(first));
  totals.batch_changed_on_growth++;
  totals.same_event_on_batch_growth++;
  // Distinguish replaying a queued object from constructing the hook event anew.
  c.received(original,ctx);await c.flush();
  assert.equal(wires.at(-1),initial); totals.repeated_hook_known_time_exact++;
  const noTime={messageId:"unstamped",content:text};
  c.received(noTime,ctx);await c.flush();
  const earlier=get(wires.at(-1),"unstamped");
  now+=2000;
  c.received(noTime,ctx);await c.flush();
  const later=get(wires.at(-1),"unstamped");
  assert.equal(later.message_id,earlier.message_id); assert.equal(later.text,earlier.text);
  assert.notEqual(later.timestamp,earlier.timestamp);
  assert.notEqual(JSON.stringify(later),JSON.stringify(earlier));
  totals.repeated_hook_missing_time_changed++;
  // A real content change is not presented as an encoding-only difference.
  c.received({...original,content:text+" otra nota"},ctx);await c.flush();
  assert.notEqual(get(wires.at(-1),"same").text,first.text);
  totals.real_text_changes_visible++;
}
console.log(JSON.stringify({scenarios:fixtures.length,...totals}));
