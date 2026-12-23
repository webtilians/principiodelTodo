// DEV: local mock transport only; no account, secrets or network.
// Collector ref: 55d810da999c119127232fcfc17a66920f764c44 (blob 1c881d97682a274b567dbe311a3b79f5b3550292).
// Form: node pinned_oc02_queue_coverage.mjs <path to pinned collector.js>
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const source=readFileSync(process.argv[2]);
const {createCollector, MAX_QUEUE, BATCH, TOKEN_ENV}=await import("data:text/javascript;base64,"+source.toString("base64"));
const epoch=Date.parse("2026-12-19T00:00:00Z");
async function capture(hookSawEarly, includeLater=false) {
  const deliveries=[];
  let ready=false;
  const c=createCollector({texts:true},{
    env:{[TOKEN_ENV]:"fixture-placeholder-"+"x".repeat(12)},
    now:()=>epoch,
    fetch:async (_url, init)=>{
      if(!ready)return {ok:false,status:503};
      deliveries.push(JSON.parse(init.body));
      return {ok:true,status:200};
    },
    log:{warn(){}}
  });
  const ctx={channelId:"whatsapp",accountId:"fixture",conversationId:"fixture@g.us"};
  const event=(messageId,content,offset)=>c.received({messageId,content,timestamp:epoch+offset,metadata:{senderName:"Alex"}},ctx);
  if(hookSawEarly)event("early","Al final no quedamos",0);
  for(let i=1;i<=MAX_QUEUE;i++)event("common-"+i,i===1?"Mañana a las nueve":"Nota "+i,i);
  assert.equal(await c.flush(),false);
  assert.deepEqual(c.stats(),{waiting:MAX_QUEUE,dropped:hookSawEarly?1:0});
  ready=true;
  assert.equal(await c.flush(),true);
  if(includeLater){event("later","Al final no quedamos",60000);await c.flush();}
  assert.equal(c.stats().waiting,0);
  return {deliveries,localDrops:c.stats().dropped};
}
const missing=await capture(false), overflow=await capture(true), visible=await capture(false,true);
assert.equal(missing.localDrops,0); assert.equal(overflow.localDrops,1);
assert.deepEqual(missing.deliveries,overflow.deliveries);
assert.ok(missing.deliveries.every(b=>Object.keys(b).join(",")==="events"&&b.events.length<=BATCH));
assert.equal(missing.deliveries.flatMap(b=>b.events).length,MAX_QUEUE);
assert.equal(visible.deliveries.flatMap(b=>b.events).at(-1).message_id,"later");
assert.notDeepEqual(visible.deliveries,missing.deliveries);
console.log(JSON.stringify({identical_delivery_with_or_without_dropped_event:true,
  delivered:MAX_QUEUE,local_drops:[missing.localDrops,overflow.localDrops],batches:missing.deliveries.length,
  positive_control_delivered_visible_correction:true}));
