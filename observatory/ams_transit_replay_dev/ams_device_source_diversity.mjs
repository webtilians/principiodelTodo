// AMS DEV: frozen source lines/questions below. Exact line excerpts from pinned modules.
// Compare packing only, under a fixed shared lexical+trigram ranker (not the product hybrid).
// Run from a checkout with the pin available: node ams_device_source_diversity.mjs
import {execFileSync} from "node:child_process";
const pin="55d810da999c119127232fcfc17a66920f764c44";
const pins={"openclaw_inbox":"2bd3dbcf070456cf5af3c7c7109208b243593755","remote_device_chat":"fc091b0c4c348f8209b63e9fb04295e86cba58e9","remote_device_api":"5fa3c3c97fc47bded16b50440a8eceb33dda9ede","remote_device_phone":"c492cf0722d2f9bb0815fbecb898b2464d721c55"};
function run(src){
 const spec=[
 ["edit","openclaw_inbox",17,19],["iType","openclaw_inbox",71,73],["iDelay","openclaw_inbox",68,71],
 ["iDedupe","openclaw_inbox",249,257],["iRedact","openclaw_inbox",165,170],["iClear","openclaw_inbox",297,302],
 ["split","openclaw_inbox",20,23],["apiType","remote_device_api",82,82],["apiDedupe","remote_device_api",988,993],
 ["apiRedact","remote_device_api",926,933],["apiLimit","remote_device_api",105,109],
 ["size","remote_device_chat",41,45],["continue","remote_device_chat",85,90],["chatLegacy","remote_device_chat",120,122],
 ["phoneLimits","remote_device_phone",34,44],["phoneReject","remote_device_phone",89,97],
 ];
 const queries=[
 ["late edits and deletion once the conversation episode is handed over; edit event type on Device API",["edit","apiType"]],
 ["duplicate event on ingestion and server; what is returned when the event id already exists",["iDedupe","apiDedupe"]],
 ["message text suppressed when secret at the PC and server",["iRedact","apiRedact"]],
 ["chat conversation split into parts and allowed quote text budget",["split","size"]],
 ["how are continued episode messages counted; split texts fit as several events",["split","continue"]],
 ["time unsent text waits on disk and when messages lose their body after handover",["iDelay","iClear"]],
 ["what maximum phone notification field is and how the reader refuses it",["phoneLimits","phoneReject"]],
 ];
 const bytes=t=>encodeURIComponent(t).replace(/%[\da-f]{2}/gi,"x").length;
 const tok=s=>s.toLowerCase().match(/[a-z_]{2,}/g)??[];
 const tri=s=>new Set(s.join(" ").split("").map((_,i,a)=>a.slice(i,i+3).join("")).filter(x=>x.length===3));
 const rows=spec.map(([id,file,a,b])=>({id,file,a,b,text:src[file].split("\n").slice(a-1,b).join("\n")}));
 const order=(q,rs)=>{
  const qt=tok(q), qg=tri(qt);
  const score=r=>{
   const rt=tok(r.text), rg=tri(rt);
   const lexical=qt.reduce((n,x)=>n+(rt.includes(x)?Math.log(1+rs.length/(1+rs.filter(y=>tok(y.text).includes(x)).length)):0),0);
   return lexical+3*[...qg].filter(x=>rg.has(x)).length/Math.max(1,qg.size);
  };
  return [...rs].sort((a,b)=>score(b)-score(a)); // equal scores preserve given physical order
 };
 const encode=rs=>JSON.stringify(rs.map(r=>[r.file,r.a,r.b,r.text]));
 const fit=(rs,cap,initial=[])=>rs.reduce((out,r)=>out.includes(r)||bytes(encode([...out,r]))>cap?out:[...out,r],initial);
 const data={};
 for(const cap of [450,750,1050]){
  const tally={cases:0,flat:0,diverse:0,flatEvidence:0,diverseEvidence:0,lostComplete:0,addedComplete:0,
              evidenceLost:0,evidenceAdded:0,pairOutsideTop8:0,pairCannotFit:0};
  for(const [q,gold] of queries)for(const population of [rows,[...rows].reverse()]){
   const ranked=order(q,population).slice(0,8), first=ranked[0];
   const different=ranked.find(r=>r.file!==first.file && bytes(encode([first,r]))<=cap);
   const flat=fit(ranked,cap), diverse=fit(ranked,cap,different?[first,different]:[]);
   const hits=chosen=>new Set(chosen.map(r=>r.id).filter(k=>gold.includes(k)));
   const a=hits(flat),b=hits(diverse);
   tally.cases++;tally.flat+=+(a.size===2);tally.diverse+=+(b.size===2);
   tally.flatEvidence+=a.size;tally.diverseEvidence+=b.size;
   tally.lostComplete+=+(a.size===2&&b.size!==2);tally.addedComplete+=+(b.size===2&&a.size!==2);
   tally.evidenceLost+=[...a].filter(k=>!b.has(k)).length;tally.evidenceAdded+=[...b].filter(k=>!a.has(k)).length;
   tally.pairOutsideTop8+=+(!gold.every(k=>ranked.some(r=>r.id===k)));
   tally.pairCannotFit+=+(bytes(encode(rows.filter(r=>gold.includes(r.id))))>cap);
   for(const chosen of [flat,diverse]) if(bytes(encode(chosen))>cap||JSON.parse(encode(chosen)).some((row,i)=>row[3]!==chosen[i].text))throw Error("budget/line evidence");
  }
  data[cap]=tally;
 }
 return data;
}
const sources=Object.fromEntries(Object.entries(pins).map(([m,blob])=>{
 const file=pin+":src/infinito3/"+m+".py";
 if(execFileSync("git",["rev-parse",file],{encoding:"utf8"}).trim()!==blob)throw Error("wrong blob "+m);
 return [m,execFileSync("git",["show",file],{encoding:"utf8"})];
}));
console.log(JSON.stringify(run(sources),null,2));
