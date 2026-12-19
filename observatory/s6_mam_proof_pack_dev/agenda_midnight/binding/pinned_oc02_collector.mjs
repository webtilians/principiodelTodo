// Replays the pinned OC-02 collector, using fictional hook input only. No account or network.
// Run from the repository root: node observatory/s6_mam_proof_pack_dev/agenda_midnight/binding/pinned_oc02_collector.mjs
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
const ref = "55d810da999c119127232fcfc17a66920f764c44";
const path = "integrations/openclaw/plugins/infinito-collector/collector.js";
assert.equal(execFileSync("git", ["rev-parse",ref+":"+path], {encoding:"utf8"}).trim(),"1c881d97682a274b567dbe311a3b79f5b3550292");
const source = execFileSync("git",["show",ref+":"+path]);
const collector = await import("data:text/javascript;base64,"+source.toString("base64"));
function checkCollector({ toInboxEvent, writtenByAccount }) {
  const ms = Date.parse("2026-12-18T23:03:00Z");
  const ctx = { channelId: "whatsapp", accountId: "fixture-account", conversationId: "test@g.us" };
  const config = { channels: new Set(["whatsapp"]), texts: true };
  const event = { from: "test@g.us", messageId: "m2", content: "Mañana a las nueve", timestamp: ms };
  const run = (event, now = ms) => toInboxEvent(event, ctx, config, now);
  const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
  const a = { ...event, metadata: { senderName: "Alex", senderId: "sender-a", replyToId: "m1" } };
  const b = { ...event, metadata: { senderName: "Alex", senderId: "sender-b", replyToId: "m0" } };
  const noTime = { ...event, timestamp: undefined };
  const badTime = { ...event, timestamp: "not-a-date" };
  const metaOnly = { ...noTime, metadata: { timestamp: ms } };
  return {
    messageIdPreserved: run(event).message_id === "m2",
    measuredTimestampPreserved: run(event, ms + 1000).timestamp === ms,
    metadataTimestampPreserved: run(metaOnly, ms + 1000).timestamp === ms,
    timestampAcrossMidnightChangesOutput: run({...event,timestamp:ms-360000}).timestamp !== run(event).timestamp,
    missingTimestampIndistinguishableFromMeasuredAtReceipt: same(run(noTime), run(event)),
    invalidTimestampIndistinguishableFromMeasuredAtReceipt: same(run(badTime), run(event)),
    distinctReplyIdChangesNothing: same(run(a), run({...a,metadata:{...a.metadata,replyToId:"m0"}})),
    sameNameDistinctSenderIdChangesNothing: same(run(a),run({...a,metadata:{...a.metadata,senderId:b.metadata.senderId}})),
    differentVisibleNameChangesOutput: !same(run(a),run({...a,metadata:{...a.metadata,senderName:"Bea"}})),
    accountComparisonPositiveControl: writtenByAccount({}, {to:"+34999999999",senderE164:"+34999999999"}) &&
      !writtenByAccount({}, {to:"+34999999999",senderE164:"+34888888888"}),
  };
}
const result = checkCollector(collector);
for (const [name, passed] of Object.entries(result)) assert.equal(passed, true, name);
console.log(JSON.stringify(result,null,2));
