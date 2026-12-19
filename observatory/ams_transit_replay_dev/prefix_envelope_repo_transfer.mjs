/*
# AMS DEV — transfer the reversible envelope to real repository text
Frozen 2026-12-18, before execution. Use pinned public project files, not user memories/held-out fixtures: S1.14 results, S1.16 results, S1.15 policy source, and independent comparison findings. First six nonempty contiguous blocks delimited by a blank line for each; keep UTF-8 start/end offsets and exact content. Layouts: four document-local streams, a fixed round-robin stream; original and reverse orders, 400/800/1600 encoded bytes. Contrast flat compact arrays, repeated metadata dictionary and minimum-of-both per prefix under the same ordered evidence prefix. Require exact decode and no missing flat source IDs; report coverage reductions for corpus and compare actual byte sizes including header. This is a pinned transport test, not retrieval, token compression or storage optimization. Store code with source pins and resulting metrics, not expanded documents. No real memory/production changes.

Observed four pinned files: 400/800/1600 bytes, flat 9/16/30 vs 10/19/37 with interned repeated metadata, zero baseline sources removed, two vs zero full streams at 1600. Available appearances 88 in each cap from overlapping layouts and reversed order, not 88 unique notes. One ordered block may be too long for either format; the method deliberately does not reorder or truncate. Smaller and variable gain than the six synthetic strata. This test reproduces exact source bytes fetched via the GitHub connector, and the CLI reads the same verified blobs via `git show` when all four pinned commits are present in the checkout (fetch their branches separately if shallow). Result provides no indication of token savings or production.
*/
import {execFileSync} from 'node:child_process';
const pins=[{"ref":"7113a9df709a75857d75b3d6e4b4c1776249c04e","path":"docs/MAM_S114_RESULTS.md","blob":"7065a82af0d3593628ee86cefd9a8cff14570fdb"},{"ref":"e2e4b4b3487fcc21fb003f24f54ad81c89958972","path":"docs/MAM_S116_RESULTS.md","blob":"4d2136728cfaad1475a36cc48b6973a568b73594"},{"ref":"4fc56e23cad1d02b798d7f27e24ed3f75062a0e7","path":"scripts/mam_s115_policy.py","blob":"54f87ca25301427cacdb4a03631f2476cfcda174"},{"ref":"49e0c209a228174f66f151df904971a4c32905d0","path":"observatory/s6_mam_proof_pack_dev/s6_boe_native/rows/language/scopes/phrasing/polarity/RESULTS.md","blob":"b3a7f7991745259364b7743315c6de826e98c183"}];
function compare(files){
const bytes=s=>encodeURIComponent(s).replace(/%[\da-f]{2}/gi,"x").length;
const encodeFlat=a=>JSON.stringify([0,a]);
function encodeDict(rows){
 const freq=new Map(),table=[];
 for(const a of rows)for(const k of [1,2,3])freq.set(a[k],(freq.get(a[k])??0)+1);
 for(const a of rows)for(const k of [1,2,3])if(freq.get(a[k])>1&&!table.includes(a[k]))table.push(a[k]);
 return JSON.stringify([1,table,rows.map(a=>a.map((v,k)=>[1,2,3].includes(k)&&table.includes(v)?table.indexOf(v):v))]);
}
function decode(s){
 const a=JSON.parse(s);
 return a[0]===0?a[1]:a[2].map(row=>row.map((v,k)=>[1,2,3].includes(k)&&typeof v==="number"?a[1][v]:v));
}
const adaptive=p=>{const a=encodeFlat(p),b=encodeDict(p);return bytes(a)<=bytes(b)?a:b;};
const makeRows=f=>{
 const all=[...f.text.matchAll(/(?:^|\n\n+)([\s\S]*?)(?=\n\n+|$)/g)].filter(m=>m[1].trim()).slice(0,6);
 return all.map((b,i)=>{
   const at=b.index+b[0].length-b[1].length,start=bytes(f.text.slice(0,at)),end=start+bytes(b[1]);
   if(f.text.slice(at,at+b[1].length)!==b[1])throw Error("span");
   return [f.blob.slice(0,8)+"-"+i,"webtilians/principiodelTodo",f.path,f.ref,start,end,b[1]];
 });
};
const groups=files.map(makeRows);
const mixed=Array.from({length:6},(_,i)=>groups.flatMap(g=>g[i]?[g[i]]:[])).flat();
const metrics={};const results=[];
for(const [stream,ordered] of [...groups,mixed].entries())for(const order of [0,1])for(const cap of [400,800,1600]){
 const rows=order?ordered.slice().reverse():ordered;
 const codecs={flat:encodeFlat,dict:encodeDict,adaptive};
 const arms={};
 for(const [name,enc] of Object.entries(codecs)){
   const cand=[[],...rows.map((_,i)=>rows.slice(0,i+1))].filter(p=>bytes(enc(p))<=cap).at(-1);
   const payload=enc(cand),out=decode(payload);
   if(JSON.stringify(out)!==JSON.stringify(cand))throw Error("roundtrip");
   arms[name]={n:out.length,bytes:bytes(payload),ids:out.map(x=>x[0])};
 }
 for(const v of Object.values(arms))v.dropped=arms.flat.ids.filter(x=>!v.ids.includes(x)).length;
 results.push({stream,order,cap,max:rows.length,arms});
}
for(const cap of [400,800,1600]){
 const rr=results.filter(r=>r.cap===cap);
 metrics[cap]={available:rr.reduce((n,r)=>n+r.max,0),arms:Object.fromEntries(["flat","dict","adaptive"].map(m=>[m,{rows:rr.reduce((n,r)=>n+r.arms[m].n,0),dropped:rr.reduce((n,r)=>n+r.arms[m].dropped,0),complete:rr.filter(r=>r.arms[m].n===r.max).length}]))};
}
return {metrics,results,groups:groups.map(g=>g.map(x=>[x[0],x[4],x[5]]))};
}
const files=pins.map(f=>{ const ref=f.ref+':'+f.path; if(execFileSync('git',['rev-parse',ref],{encoding:'utf8'}).trim()!==f.blob) throw Error('unmatched blob '+ref); return {...f,text:execFileSync('git',['show',ref],{encoding:'utf8'})}; });
console.log(JSON.stringify(compare(files),null,2));
