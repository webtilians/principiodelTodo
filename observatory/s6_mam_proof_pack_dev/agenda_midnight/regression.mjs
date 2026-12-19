/*
MAM #377 DEV — retrospective pinned regression set, 2026-12-19 Europe/Madrid.
These checks reproduce earlier isolated claims, not a held-out test. Do not sum counts:
inputs overlap conceptually, and each set replays the same cases in two orders.
All seven were independently rerun from exact blob bytes in V8 before publication.
Requires a checkout with the pinned commit. CLI runs the pinned blobs, not mutable paths.
A green result does not verify end-to-end WhatsApp extraction, authorization, coverage,
real time zones in messages without offsets, or a second app reopening sources.
Suggested next gate: one authorized instrumented test on explicitly fictional input,
otherwise no integration or green production claim.
*/
import {execFileSync} from "node:child_process";
const ref="de71212cec4affff6762715e708c0eecd9e8c733", root="observatory/s6_mam_proof_pack_dev/agenda_midnight";
const select=[
  {
    "path": "audit.mjs",
    "arm": "guard",
    "metric": "exact",
    "want": 40,
    "got": 40,
    "blob": "7d36ec2033b70e8bf2ee9d966dc7436f835caa84",
    "cases": 40
  },
  {
    "path": "binding/claim_local_hold.mjs",
    "arm": "localized",
    "metric": "exact",
    "want": 44,
    "got": 44,
    "blob": "7040900aed856bc7520b30b08d5d8eddc1fd6001",
    "cases": 48
  },
  {
    "path": "binding/guarded_confirmation.mjs",
    "arm": "guarded",
    "metric": "exact",
    "want": 44,
    "got": 44,
    "blob": "624fb8c845079e136cbc07c1e9e24fa4a6577c6e",
    "cases": 44
  },
  {
    "path": "binding/versioned_confirmation.mjs",
    "arm": "carried",
    "metric": "exact",
    "want": 40,
    "got": 40,
    "blob": "d7804b34e29c44d6e4d4f87f6bd0191f48161f5c",
    "cases": 40
  },
  {
    "path": "binding/strict_civil_time.mjs",
    "arm": "zoned",
    "metric": "exact",
    "want": 36,
    "got": 36,
    "blob": "788be853dc529811c8682f40ff09e242038a5640",
    "cases": 36
  },
  {
    "path": "binding/compound_decision.mjs",
    "arm": "compound",
    "metric": "exact",
    "want": 36,
    "got": 36,
    "blob": "c432b0ec19591ac2e7e6ba535fa5173716b3385a",
    "cases": 36
  },
  {
    "path": "binding/recipient_evidence.mjs",
    "arm": "complete",
    "metric": "exact",
    "want": 36,
    "got": 36,
    "blob": "86722eea1a26216b2d9b563f96db51ff3492b934",
    "cases": 36
  }
];
const run=(bin,args,extra={})=>execFileSync(bin,args,{encoding:"utf8",...extra});
for(const t of select){
 const object=ref+":"+root+"/"+t.path;
 if(run("git",["rev-parse",object]).trim()!==t.blob)throw Error("unexpected blob "+object);
 const source=run("git",["show",object]);
 const out=JSON.parse(run(process.execPath,["--input-type=module","-"],{input:source}));
 if(out.metrics?.[t.arm]?.[t.metric]!==t.want)throw Error("regression "+t.path);
 if((out.rows??out.casesOut).length!==t.cases)throw Error("unexpected case count "+t.path);
 console.log(t.path,t.arm,out.metrics[t.arm][t.metric]);
}
