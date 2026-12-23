/*
# AMS DEV — reversible envelope to make room without displacing evidence
Frozen before run, 2026-12-18. Prior #329 policies compressed decision space by displacing evidence when provenance was incomplete. Here hold ranking fixed and never remove a record to add another. Compare flat JSON arrays (compact baseline), envelope with interned repeated metadata fields, and choose smaller reversible encoding per prefix. No content/authority-based deduplication: document IDs, versions, original text and provenance decode byte-for-byte; matching text in separate rows must stay distinct. Six transfer strata from synthetic dispatch, exhaustive longest fixed prefix; compare 240/400/640 serialized UTF-8 bytes against save-all. All decoding validate complete ordered rows, compare exactly which previously retrieved source IDs remain. This is serialized-data budget, not LLM token cost or HTTP deployment. Tag/header charged. No production, removals or storage changes.

Across 18 synthetic groups, flat → envelope recovered 24→27, 42→57 and 60→99 rows at 240/400/640 serialized bytes. All 108 rows present in unbounded output. No row the baseline includes is lost, because the adaptive choice can always return baseline bytes and only considers prefixes of the same rank order. At 640 bytes full packets 3→12 of 18, at 240 0→3 and at 400 both 3. Dict and adaptive tie in row count for this matrix; adaptive always uses <= byte length on any chosen prefix. Distinct records with identical texts/revisions and UTF-8 accents/emoji all decode exactly; independently generated payload rows not measured. This uses a purpose-built compact wire format and compares against preexisting array transport as a stand-in; decoded prompt is not smaller, no production or persistence claims. Run node to reproduce.
*/
function run(){
const types=["long-shared","short-shared","long-distinct","mixed","same-text-independent","utf8-revisions"];
const slots=[1,2,3],caps=[240,400,640];
function input(f,seed){
 const label="sector-"+seed;
 return Array.from({length:6},(_,i)=>{
 const distinct=i+"-"+seed;
 let origin="estación municipal / operación de mantenimiento "+label,scope="coordinación / relevo de personal / "+label,kind="estado confirmado en acta y sellado por responsable";
 let body="Aviso "+i+": comprobación de puerta "+label+"; conservar recambio.", rev=i+1;
 if(f==="short-shared"){origin="R";scope="X";kind="ok";body="aviso "+i;}
 if(f==="long-distinct"){origin="origen autorizado "+distinct;scope="asunto válido "+distinct;kind="clase "+distinct;}
 if(f==="mixed"&&i%2){origin="brigada "+distinct;kind="en revisión";body="entrega en recepción";}
 if(f==="same-text-independent"){body="Puerta cerrada en revisión";origin=i%2?"acta de personal remoto "+label:"parte de equipo presencial "+label;}
 if(f==="utf8-revisions"){scope="cierre puerta norte · Málaga "+label;body=i===4?"cambio revocado; ver acta 🧾":"nota revisión 🧰: número "+i+" todavía vigente";}
 return [label+"-e"+i,origin,scope,kind,rev,body];
 });
}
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
 if(a[0]===0)return a[1];
 if(a[0]!==1)throw Error("unsupported envelope");
 return a[2].map(row=>row.map((v,k)=>[1,2,3].includes(k)&&typeof v==="number"?a[1][v]:v));
}
const codecs={flat:encodeFlat,dict:encodeDict,adaptive:r=>{
 const a=encodeFlat(r),b=encodeDict(r);return bytes(a)<=bytes(b)?a:b;
},all:encodeFlat};
const arr=[];
for(const f of types)for(const seed of slots)for(const cap of caps){
 const rows=input(f,seed), arms={};
 for(const [name, codec] of Object.entries(codecs)){
   const all=rows.map((_,i)=>rows.slice(0,i+1));all.unshift([]);
   const chosen=name==="all"?rows:all.filter(p=>bytes(codec(p))<=cap).at(-1);
   const encoded=codec(chosen),out=decode(encoded);
   if(JSON.stringify(chosen)!==JSON.stringify(out))throw Error("reconstruction mismatch");
   if(name!=="all"&&bytes(encoded)>cap)throw Error("over budget");
   arms[name]={bytes:bytes(encoded),n:out.length,ids:out.map(r=>r[0])};
 }
 for(const a of Object.values(arms))a.dropped=arms.flat.ids.filter(id=>!a.ids.includes(id)).length;
 arr.push({f,seed,cap,arms});
}
const metrics={};
for(const cap of caps){
const r=arr.filter(x=>x.cap===cap);
metrics[cap]=Object.fromEntries(Object.keys(codecs).map(m=>[m,{rows:r.reduce((n,x)=>n+x.arms[m].n,0),dropped:r.reduce((n,x)=>n+x.arms[m].dropped,0),complete:r.filter(x=>x.arms[m].n===6).length,less:r.filter(x=>x.arms[m].n<x.arms.flat.n).length}]));
}
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,arr},null,2));
return {metrics,arr};
}
run();
