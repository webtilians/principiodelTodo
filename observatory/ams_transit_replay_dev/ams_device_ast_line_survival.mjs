// AMS DEV. Same previous frozen input. AST boundaries from Python standard library, no imports from target source.
// Optional argument is a directory containing already verified snapshots; default verifies checked-in blobs via git.
import {execFileSync} from "node:child_process";
import {readFileSync} from "node:fs";
const pin="55d810da999c119127232fcfc17a66920f764c44";
const pins={"openclaw_inbox":"2bd3dbcf070456cf5af3c7c7109208b243593755","remote_device_chat":"fc091b0c4c348f8209b63e9fb04295e86cba58e9","remote_device_api":"5fa3c3c97fc47bded16b50440a8eceb33dda9ede","remote_device_phone":"c492cf0722d2f9bb0815fbecb898b2464d721c55"};
function run(src){
 const atoms=JSON.parse(execFileSync("python3",["-I","-c","import ast,json,sys\ndata=json.load(sys.stdin)\ncontainer=(ast.If,ast.For,ast.AsyncFor,ast.While,ast.Try,ast.With,ast.AsyncWith,ast.Match)\ndef runs(s):\n tree=ast.parse(s)\n return [(n.lineno,n.end_lineno,isinstance(n,container)) for n in ast.walk(tree)\n         if isinstance(n,ast.stmt) and hasattr(n,'lineno') and not isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))]\nprint(json.dumps({key:runs(value) for key,value in data.items()}))"],{input:JSON.stringify(src),encoding:"utf8"}));
 const spec=[
 ["edit","openclaw_inbox",17,19],["iType","openclaw_inbox",71,73],["iDelay","openclaw_inbox",68,71],
 ["iDedupe","openclaw_inbox",249,257],["iRedact","openclaw_inbox",165,170],["iClear","openclaw_inbox",297,302],
 ["split","openclaw_inbox",20,23],["apiType","remote_device_api",82,82],["apiDedupe","remote_device_api",988,993],
 ["apiRedact","remote_device_api",926,933],["apiLimit","remote_device_api",105,109],
 ["size","remote_device_chat",41,45],["continue","remote_device_chat",85,90],["chatLegacy","remote_device_chat",120,122],
 ["phoneLimits","remote_device_phone",34,44],["phoneReject","remote_device_phone",89,97],
 ];
 const queries=[
 ["late edits and deletion once the conversation episode is handed over; edit event type on Device API",{edit:[18,19],apiType:[82]}],
 ["duplicate event on ingestion and server; what is returned when the event id already exists",{iDedupe:[250,251,254,255,256,257],apiDedupe:[991,992,993]}],
 ["message text suppressed when secret at the PC and server",{iRedact:[167,168],apiRedact:[930,931]}],
 ["chat conversation split into parts and allowed quote text budget",{split:[22,23],size:[43]}],
 ["how are continued episode messages counted; split texts fit as several events",{split:[22,23],continue:[85,86,87,88,89,90]}],
 ["time unsent text waits on disk and when messages lose their body after handover",{iDelay:[69,70,71],iClear:[298,299,300]}],
 ["what maximum phone notification field is and how the reader refuses it",{phoneLimits:[44],phoneReject:[89,90,91]}],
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

 function crop(r,q,width) {
  const b=r.text.split("\n");
  if(b.length<=width)return r;
  const qt=new Set(tok(q));
  const windows=b.slice(0,b.length-width+1).map((_,i)=>({
    i,score:tok(b.slice(i,i+width).join(" ")).filter(w=>qt.has(w)).length
  })).sort((a,b)=>b.score-a.score||a.i-b.i);
  const a=windows[0].i;
  return {...r,a:r.a+a,b:r.a+a+width-1,text:b.slice(a,a+width).join("\n")};
 }
 function coherent(r,q) {
    // Start from same four-line anchor; require full statements and their guard if fully present.
    // Unknown enclosing guard => retain base excerpt rather than pretend the rule is complete.
    const anchor=crop(r,q,4);
    if(anchor.a===r.a&&anchor.b===r.b)return r;
    const raw=atoms[r.file];
    const touched=raw.filter(([a,b])=>a<=anchor.b&&b>=anchor.a);
    if(!touched.length)return r;
    const lo=Math.min(anchor.a,...touched.map(([a])=>a));
    const hi=Math.max(anchor.b,...touched.map(([,b])=>b));
    if(lo<r.a||hi>r.b)return r;
    return {...r,a:lo,b:hi,text:src[r.file].split("\n").slice(lo-1,hi).join("\n")};
 }
 const data={};
 for(const cap of [450,750,1050]) {
  const totals={};
  for(const policy of ["full","4lines","logical","full_first_then_logical"]) {
   const t={cases:0,complete:0,completeById:0,misleadingIdComplete:0,fullLinesCovered:0,lostBaselineEvidence:0,lostBaselineComplete:0,cropped:0};
   for(const [q,gold] of queries)for(const population of [rows,[...rows].reverse()]) {
    const rank=order(q,population).slice(0,8), baseline=fit(rank,cap);
    const chosen=policy==="full"?baseline:policy==="logical"?fit(rank.map(r=>coherent(r,q)),cap):
      policy==="4lines"?fit(rank.map(r=>crop(r,q,4)),cap):
      fit(rank.filter(r=>!baseline.includes(r)).map(r=>coherent(r,q)),cap,baseline);
    if(bytes(encode(chosen))>cap||chosen.some(r=>r.text!==src[r.file].split("\n").slice(r.a-1,r.b).join("\n")))throw Error("span or cost");
    const full=(set,id)=>set.some(r=>r.id===id&&gold[id].every(x=>x>=r.a&&x<=r.b));
    const actual=Object.keys(gold).filter(id=>full(chosen,id));
    const ref=Object.keys(gold).filter(id=>full(baseline,id));
    const byId=Object.keys(gold).every(id=>chosen.some(r=>r.id===id));
    t.cropped+=chosen.filter(r=>!rank.some(full=>full.id===r.id&&full.a===r.a&&full.b===r.b)).length;
    t.cases++;t.complete+=+(actual.length===2);t.completeById+=+byId;
    t.misleadingIdComplete+=+(byId&&actual.length!==2);
    t.fullLinesCovered+=actual.length;t.lostBaselineEvidence+=ref.filter(id=>!actual.includes(id)).length;
    t.lostBaselineComplete+=+(ref.length===2&&actual.length!==2);
   }
   totals[policy]=t;
  }
  data[cap]=totals;
 }
 return data;
}
const sources=Object.fromEntries(Object.entries(pins).map(([m,blob])=>{
 if(process.argv[2])return [m,readFileSync(process.argv[2]+"/"+m+".py","utf8")];
 const file=pin+":src/infinito3/"+m+".py";
 if(execFileSync("git",["rev-parse",file],{encoding:"utf8"}).trim()!==blob)throw Error("wrong blob "+m);
 return [m,execFileSync("git",["show",file],{encoding:"utf8"})];
}));
console.log(JSON.stringify(run(sources),null,2));
