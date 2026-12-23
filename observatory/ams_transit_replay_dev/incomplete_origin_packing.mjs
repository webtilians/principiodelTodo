/*
# AMS DEV / Conservative read packing with incomplete-origin event captures
Frozen 2026-12-18. Prior #329 synthetic transport assay showed safe exact-key replay cannot help a low cap when IDs are missing. Check if soft diversity across exact body variants during read packing helps, without deletion or conflating distinct records. Compare lexical relevance+recency, unconditional body diversity, and constrained diversity that reserves an earlier alternative only when it explicitly matches an independent field named by the query. Also save-all ceiling. New fictional service handover records, 6 families x 4 rotations x 2 input orders at 448 and 672 bytes; same serialized rows fixed at 224 bytes. Hidden evidence-group labels never used by selector. Measure exact useful groups, all-evidence queries, revisions retained and wrong suppressions; require no worse family at either budget for promotion. No production writes or user messages.

At 448/672 bytes: hybrid 80/112 of 160 evidence groups (0/0 complete), body diversity 88/128 (8/16 complete), and guarded 88/120 (8/8 complete). Save-all 160/160 with 48/48 complete per cap at 896 bytes. Body diversity drops 24 groups from the hybrid pack per cap (independent same-text, separate revisions, and ambiguous fields); guarded drops eight unique same-field evidence groups per cap (one per rotation/order in that family), despite equal counts for its stratum after adding an alternative. Therefore neither version moves out of DEV: gains mask real substitutions. No per-record suppression or deletion; all originals remain unmodified. Purpose-built lexical synthetic fixtures, rotations and permutations not independent samples. Missing verified origin data cannot be recovered by lexical novelty. Run node to reproduce.
*/
function run(){
const families=["unnamed-replay","named-fields","independent","unnamed-revisions","ambiguous","same-field"];
function setup(f,i){
const topic="parte sala-"+i;
const row=(id,t,msg,need)=>({id,t,text:topic+" "+msg,need});
const r=(id,t,msg,need)=>row(id,t,msg,need);
switch(f){
case "unnamed-replay": return [topic,[r("a",1,"tarea anterior","a"),r("b",2,"aviso recibido","b"),r("c",3,"aviso recibido","b"),r("d",4,"aviso recibido","b")]];
case "named-fields": return [topic+" llave acceso",[r("a",1,"llave segunda en recepción","a"),r("b",2,"acceso rampa abierta","b"),r("c",3,"acceso rampa abierta","b"),r("d",4,"acceso abierta","b")]];
case "independent":return [topic+" puerta",[r("a",1,"turno noche","a"),r("b",2,"puerta cerrada","b"),r("c",3,"puerta cerrada","c"),r("d",4,"puerta cerrada","d")]];
case "unnamed-revisions":return [topic+" ventana",[r("a",1,"ventana histórica texto A","a"),r("b",2,"ventana descriptor antiguo","b"),r("c",3,"ventana volvió a cambiar","c"),r("d",4,"ventana volvió a cambiar","d")]];
case "ambiguous":return [topic+" llave acceso",[r("a",1,"llave pin provisional","a"),r("b",2,"llave acceso biométrico","b"),r("c",3,"llave acceso biométrico","c"),r("d",4,"llave acceso biométrico","d")]];
case "same-field":return [topic+" llave acceso",[r("a",1,"acceso puerto revisión 0","a"),r("b",2,"llave baja revocada","b"),r("c",3,"llave reactivada","c"),r("d",4,"llave estado cerrado","d")]];
}}
const fields=["llave","acceso"];
const words=s=>s.split(" ");
const bytes=s=>encodeURIComponent(s).replace(/%[\da-f]{2}/gi,"x").length;
const width=224;
const tokenFields=(s,subset)=>subset.filter(x=>words(s).includes(x));
const rank=(rows,q)=>rows.slice().sort((a,b)=>{const s=x=>words(q).filter(w=>words(x.text).includes(w)).length;return s(b)-s(a)||b.t-a.t||a.id.localeCompare(b.id);});
const methods=["all","hybrid","diverse","guarded"];
const results=[];
for(const family of families)for(let i=1;i<=4;i++)for(const order of [0,1])for(const cap of [448,672]){
 const [q,data]=setup(family,i),target=new Set(data.map(r=>r.need));
 const ranked=rank(order?data.slice().reverse():data,q);
 const arms={};
 for(const m of methods){
  const n=cap/width, seen=new Set(), req=tokenFields(q,fields);
  let sel;
  if(m==="all")sel=ranked;
  else if(m==="diverse"){
   const unique=ranked.filter(x=>{if(seen.has(x.text))return false;seen.add(x.text);return true;});
   sel=[...unique,...ranked.filter(x=>!unique.includes(x))].slice(0,n);
  }else if(m==="guarded"){
   sel=ranked.slice(0,n);const covered=new Set(sel.flatMap(x=>tokenFields(x.text,req)));
   if(req.length===2&&covered.size===1&&n>=2){
     const wanted=req.find(x=>!covered.has(x));
     const other=ranked.find(x=>{const f=tokenFields(x.text,req);return f.length===1&&f[0]===wanted;});
     if(other)sel[n-1]=other;
   }
  }else sel=ranked.slice(0,n);
  const pack=sel.map(({need,...row})=>{const s=JSON.stringify(row);if(bytes(s)+1>width)throw Error("row budget");return s+" ".repeat(width-bytes(s)-1)+"\n";}).join("");
  if(m!=="all"&&bytes(pack)>cap)throw Error("over budget");
  const groups=new Set(sel.map(r=>r.need));
  arms[m]={useful:groups.size,complete:groups.size===target.size,ids:sel.map(r=>r.id),bytes:bytes(pack),lostDistinctVsHybrid:0};
 }
 const hybrid=new Set(arms.hybrid.ids.map(id=>ranked.find(r=>r.id===id).need));
 for(const m of methods){
   const have=new Set(arms[m].ids.map(id=>ranked.find(r=>r.id===id).need));
   arms[m].lostDistinctVsHybrid=[...hybrid].filter(x=>!have.has(x)).length;
 }
 results.push({family,cap,i,order,max:target.size,arms});
}
const aggregated={};
for(const cap of [448,672])for(const family of [...families,"total"]){
 const rows=results.filter(r=>r.cap===cap&&(family==="total"||r.family===family));aggregated[cap+"-"+family]={max:rows.reduce((n,r)=>n+r.max,0),trials:rows.length,arms:Object.fromEntries(methods.map(m=>[m,["useful","complete","lostDistinctVsHybrid"].map(k=>rows.reduce((n,r)=>n+Number(r.arms[m][k]),0))]))};
}
for(const r of results.filter(r=>!r.order)){const v=results.find(s=>s.order&&s.family===r.family&&s.i===r.i&&s.cap===r.cap);if(JSON.stringify(r.arms)!==JSON.stringify(v.arms))throw Error("order instability");}
if(globalThis.process?.argv?.length)console.log(JSON.stringify({aggregated,results},null,2));
return {aggregated,results};
}
run();
