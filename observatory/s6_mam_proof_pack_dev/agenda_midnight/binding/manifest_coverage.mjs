/*
# DEV generation-bound coverage versus equal count
Frozen before run, 2026-12-18. Operationalized follow-up to 93c32a2: replace supplied completeness bit with a scoped publisher manifest tied to a known head and complete row content. 18 independent fictional snapshot failures/success controls and reverse-delivery replay. Equal count is compared with matching IDs under scoped, authorized current-head manifest, then exact IDs+revision+status+value match. All comparisons use the same local rows and compact 192-B decision, two citation IDs maximum. With no trusted/current head or if any scope mismatch, do not report definitive answers. As a client verification diagnostic, manifest and known head are fixture inputs; linear checking is not a storage/cache or benchmark claim. Canonical strings simulate a content commitment without claiming cryptographic implementation. Gate: no false current/resolved/conflict statuses and no wrong conflict evidence. Status is scored together with named value and ordered evidence. No production or real rows.

At two replay orders: count equals 14/36 exact and 22 false decisions; validated scope/freshness and IDs 26/36 exact with 10 false decisions; exact scoped manifest row content 36/36 (zero false decisions and no missed known result). Equal IDs miss changed revision, altered payload/status and still-visible withdrawn rows. Competing eligible values appear as conflict with both IDs under the same cap, not evidence that a different client can open them. For the last two arms, trust of scope issuer and generation information are supplied; canonical strings are not a signed manifest implementation. Selection does not need an oracle completeness bit in this assay, but still depends on a trustworthy head independent of cache and on publisher coverage of all relevant sources. Replay order stable, not two. No extant benchmark or production data modified. Run node to reproduce.
*/
function run(){
const r=(id,rev,value,status="active")=>({id,rev,value,status});
const a=r("A",1,"martes"),a2=r("A",2,"miércoles"),b=r("B",1,"jueves"),d=r("A",2,"martes","revoked"),match=r("B",1,"martes");
const C=(name,wanted,rows,expected,x={})=>({name,rows,expected,manifest:{generation:8,scope:"proyecto/asunto",verified:true,rows:wanted,...x.manifest},head:x.head===undefined?8:x.head,latent:x.latent??null});
const cases=[
C("single snapshot",[a],[a],["current","martes",["A"]]),
C("equal count wrong membership",[a],[b],["pending",null,[]]),
C("same ID stale revision",[a2],[a],["pending",null,[]]),
C("same ID and revision changed value",[a2],[{...a2,value:"jueves"}],["pending",null,[]]),
C("same ID and revision changed status",[d],[{...d,status:"active"}],["pending",null,[]]),
C("head moved before data pull",[a],[a],["pending",null,[]],{head:9}),
C("head not checked",[a],[a],["pending",null,[]],{head:null}),
C("different scope same generation",[a],[a],["pending",null,[]],{manifest:{scope:"otro/asunto"}}),
C("manifest issuer not verified",[a],[a],["pending",null,[]],{manifest:{verified:false}}),
C("exact conflict",[a,b],[b,a],["conflict",null,["A","B"]]),
C("agreeing independent values",[a,match],[match,a],["current","martes",["A"]]),
C("authoritative revocation",[d],[d],["resolved-empty",null,[]]),
C("authoritative no documents",[],[],["resolved-empty",null,[]]),
C("known missing row",[a,b],[a],["pending",null,[]]),
C("replacement in wrong position",[a,b],[a,match],["pending",null,[]]),
C("duplication can look like missing evidence",[a,b],[a,a],["pending",null,[]]),
C("one inactive and one current",[d,b],[b,d],["current","jueves",["B"]]),
C("withdrawal still in flight",[d,b],[a,b],["pending",null,[]])
];
const sort=rows=>rows.slice().sort((a,b)=>a.id.localeCompare(b.id)||a.rev-b.rev||a.status.localeCompare(b.status)||a.value.localeCompare(b.value));
const sig=rows=>JSON.stringify(sort(rows).map(r=>[r.id,r.rev,r.status,r.value]));
const ids=rows=>JSON.stringify(sort(rows).map(r=>r.id));
const compact=(c,v)=>{
 const m=c.manifest;const pending=["pending",null,[]];
 if(v==="count"){
   if(c.rows.length!==m.rows.length)return pending;
 }else{
   if(c.head===null||c.head!==m.generation||m.scope!=="proyecto/asunto"||!m.verified)return pending;
   if(v==="ids" ? ids(c.rows)!==ids(m.rows) : sig(c.rows)!==sig(m.rows))return pending;
 }
 const status=sort(c.rows).filter(x=>x.status==="active");
 if(!status.length)return ["resolved-empty",null,[]];
 const other=status.find(x=>x.value!==status[0].value);
 if(other)return ["conflict",null,[status[0].id,other.id]];
 return ["current",status[0].value,[status[0].id]];
};
const modes=["count","ids","content"];
const rows=[];for(const order of [0,1])for(const c of cases){
const input=order?{...c,rows:c.rows.slice().reverse(),manifest:{...c.manifest,rows:c.manifest.rows.slice().reverse()}}:c;
const got=Object.fromEntries(modes.map(v=>[v,compact(input,v)]));
for(const a of Object.values(got))if(a[2].length>2||encodeURIComponent(JSON.stringify(a)).replace(/%[\da-f]{2}/gi,"x").length>192)throw Error("budget");
rows.push({name:c.name,order,expected:c.expected,got});
}
const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const metrics=Object.fromEntries(modes.map(v=>[v,{exact:rows.filter(r=>eq(r.expected,r.got[v])).length,falseDecisions:rows.filter(r=>r.got[v][0]!=="pending"&&!eq(r.expected,r.got[v])).length,unresolvedMiss:rows.filter(r=>r.got[v][0]==="pending"&&r.expected[0]!=="pending").length}]));
for(const r of rows.filter(r=>!r.order))if(!eq(r.got,rows.find(s=>r.name===s.name&&s.order).got))throw Error("order instability");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
