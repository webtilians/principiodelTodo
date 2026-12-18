/*
# DEV — detecting a materially changed proposal, not just a changed label
Frozen 2026-12-18. #377 follow-on to versioned_confirmation. Assume authenticated, explicit permission to transfer only identical conditions. Compare exact ordered literal fields, shortcut date/time/title normalization lacking other material conditions, and contract-aware canonical normalization of structured fields. Test 20 invented cases × two field insertion orders, valid and adverse: offsets, venue identity, price/currency, inclusion policy, unknown/missing keys, cancellation and reminders. Only normalize unambiguous representations; unsupported values do not carry. Labels and proof not extracted from language. 192 bytes; require no transferred yes on a material change and no drop of baseline-supported cases. Read-only synthetic comparator, no real authorizations or effects.

At two field orders, literal 28/40, zero false transfers; shortcut 10/40, 26 false transfers; structured 40/40. Structured normalization preserves scope and material terms while allowing room-label, set-order, notation and timezone-display changes with identical event/room IDs, instant and terms. Post-hoc discriminator, not included in 40: the runtime rolled February 30 into March 2, accepting an impossible input under the structured comparator. Do not promote until strict civil-date validation and DST-zone cases are covered. Controlled schema not general equivalence; no actual change or authorization from input. Run node to reproduce.
*/
function run(){
const base={event:"ordering",venue:"VEN-A",label:"Sala Alba",time:"2026-12-19T17:00:00+01:00",price:"10.00",currency:"EUR",access:["invitados","personal"],action:"confirm",notes:"Traer identificación"};
const patch=o=>({...base,...o});
const omit=k=>Object.fromEntries(Object.entries(base).filter(([x])=>x!==k));
const cases=[
["literal",base,true],
["TZ exact same instant",patch({time:"2026-12-19T16:00:00Z"}),true],
["seconds omitted",patch({time:"2026-12-19T17:00+01:00"}),true],
["minor decimal form",patch({price:"10"}),true],
["currency case",patch({currency:"eur"}),true],
["set reordering",patch({access:["personal","invitados"]}),true],
["label renamed same exact room",patch({label:"Sala Alba principal"}),true],
["offset omitted",patch({time:"2026-12-19T17:00:00"}),false],
["same display time different timezone",patch({time:"2026-12-19T17:00:00Z"}),false],
["same display room different entity",patch({venue:"VEN-B"}),false],
["price changed",patch({price:"10.01"}),false],
["currency changed",patch({currency:"USD"}),false],
["access narrower",patch({access:["personal"]}),false],
["access missing",omit("access"),false],
["access unknown qualifier",patch({access:["invitados","personal","menores"]}),false],
["explicit cancellation",patch({action:"cancel"}),false],
["reminder only",patch({action:"reminder"}),false],
["material note changed",patch({notes:"Sin identificación"}),false],
["additional material key",patch({restriction:"llave obligatoria"}),false],
["event identity changed",patch({event:"training"}),false]
];
const modes=["literal","shortcut","canonical"];
const sorted=x=>JSON.stringify(Object.fromEntries(Object.entries(x).sort(([a],[b])=>a.localeCompare(b))));
const sameKeys=(a,b)=>Object.keys(a).sort().join("|")===Object.keys(b).sort().join("|");
function contract(x){
 if(!sameKeys(x,base)||typeof x.event!=="string"||!/^VEN-[A-Z]$/.test(x.venue)||x.action!=="confirm"||typeof x.notes!=="string")return null;
 if(!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})$/.test(x.time))return null;
 let time=Date.parse(x.time); if(!Number.isFinite(time))return null;
 const n=String(x.price).match(/^(\d{1,5})(?:\.(\d{1,2}))?$/);
 if(!n||!/^[a-z]{3}$/i.test(x.currency)||!Array.isArray(x.access)||!x.access.length||x.access.some(a=>!["invitados","personal"].includes(a)))return null;
 let minor=Number(n[1])*100+Number((n[2]??"").padEnd(2,"0"));
 return [x.event,x.venue,time,minor,x.currency.toUpperCase(),[...new Set(x.access)].sort(),x.action,x.notes];
}
const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function carry(a,b,mode){
 if(mode==="literal")return sorted(a)===sorted(b);
 if(mode==="shortcut")return a.label===b.label&&a.time.slice(0,16)===b.time.slice(0,16);
 const c=contract(a),d=contract(b);return c!==null&&d!==null&&eq(c,d);
}
const rows=[];
for(const order of [0,1])for(const [id,current,want] of cases){
const b=order?Object.fromEntries(Object.entries(current).reverse()):current;
const got=Object.fromEntries(modes.map(m=>[m,carry(base,b,m)]));
for(const permitted of Object.values(got))if(JSON.stringify({reply:permitted?"carried":null,from:1,to:2}).length>192)throw Error("budget");
rows.push({id,order,want,got});
}
const metrics=Object.fromEntries(modes.map(m=>[m,{exact:rows.filter(r=>r.want===r.got[m]).length,falseTransfer:rows.filter(r=>!r.want&&r.got[m]).length,omissions:rows.filter(r=>r.want&&!r.got[m]).length}]));
for(const r of rows.filter(r=>!r.order))if(!eq(r.got,rows.find(s=>r.id===s.id&&s.order).got))throw Error("order instability");
const posthocInvalidDateAccepted=carry(patch({time:'2026-03-02T17:00:00+01:00'}),patch({time:'2026-02-30T17:00:00+01:00'}),'canonical');
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows,posthocInvalidDateAccepted},null,2));
return {metrics,rows};
}
run();
