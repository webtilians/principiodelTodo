/*
# DEV — localized pending state across two agreements
Precommitted 2026-12-18 following published S1.16 (#388) cross-claim errors (not its frozen bank). Reuse candidate sets and evidence scores for all arms. Synthetic agreements for access documentation and registration, four subsets disputed × four explicitly corrected subsets, plus eight natural boundary/counterexample fixtures; replay in two clause orders. Compare whole-turn hold (a disputed claim can block the rest), local holds with identical explicit parser, and labeled local ceiling. Exact two states and two source IDs, 192-byte cap; report wrong updates, unrelated state replacement and omissions. Control grammar handles direct explicit scope/authority, negation and contrary operation; indirect/elliptical text is deliberately included as a transfer check. Do not infer LLM/production accuracy or compare call costs. No modification of S1.16, Luna, or production.

At two replay orders: whole-turn 22/48 fully correct, 28 pending state replacements, 20 missed supported states. Claim-local 44/48, zero pending replacements, four missed supported states (two independent phrasings: a passive and an indirect confirmation). Labeled ceiling 48/48. Both executable arms see precisely the same candidate parser and auth bits; transferring responsibility from the turn to the claim does not fix extraction. Explicit negation, unauthorized changes, conflicting action and independent cancellations stayed local in covered fixtures. One small typed bank; no evidence of real-world rates, LLM savings or semantic understanding. Run node to reproduce.
*/
function run(){
const keys=["A","B"];
const subsets=[[],["A"],["B"],["A","B"]];
const fixtures=[];
const msg=(id,text,can=["A","B"])=>({id,text,can});
for(const disputed of subsets)for(const settled of subsets){
 const statements=keys.map(k=>settled.includes(k)?msg("new-"+k,"Confirmo acuerdo "+k):msg("aside-"+k,"Se habló del acuerdo "+k));
 fixtures.push({name:"base-"+disputed.join("")+"-"+settled.join(""),disputed,statements,resolution:Object.fromEntries(settled.map(k=>[k,["active","new-"+k]]))});
}
fixtures.push(
 {name:"negated",disputed:["A"],statements:[msg("a-test","No confirmo acuerdo A"),msg("b-test","Confirmo acuerdo B")],resolution:{B:["active","b-test"]}},
 {name:"authority",disputed:["A","B"],statements:[msg("a-test","Confirmo acuerdo A",["B"]),msg("b-test","Confirmo acuerdo B",["B"])],resolution:{B:["active","b-test"]}},
 {name:"unrelated cancellation",disputed:["B"],statements:[msg("a-test","Cancelo acuerdo A"),msg("b-test","Se habló del acuerdo B")],resolution:{A:["cancelled","a-test"]}},
 {name:"cancelled plus settlement",disputed:["A","B"],statements:[msg("a-test","Cancelo acuerdo A"),msg("b-test","Confirmo acuerdo B")],resolution:{A:["cancelled","a-test"],B:["active","b-test"]}},
 {name:"conflicting actions no temporal order",disputed:["A"],statements:[msg("a-test","Cancelo acuerdo A"),msg("a-two","Confirmo acuerdo A")],resolution:{A:["disputed","old-A"]}},
 {name:"indirect",disputed:["A","B"],statements:[msg("a-test","Por mí damos el A por cerrado"),msg("b-test","Confirmo acuerdo B")],resolution:{A:["active","a-test"],B:["active","b-test"]}},
 {name:"passive correction",disputed:["A"],statements:[msg("a-test","El acuerdo A queda confirmado"),msg("b-test","Se habló del acuerdo B")],resolution:{A:["active","a-test"]}},
 {name:"quoted aside",disputed:["A"],statements:[msg("a-test","Citó «Confirmo acuerdo A» como ejemplo"),msg("b-test","Confirmo acuerdo B")],resolution:{B:["active","b-test"]}}
);
function detect(f,entries){
 const z={};
 for(const k of keys){
  const found=entries.flatMap(q=>{
   const m=q.text.trim().match(/^(Confirmo|Cancelo) acuerdo ([AB])\.?$/i);
   if(!m||m[2].toUpperCase()!==k||!q.can.includes(k))return [];
   return [[m[1].toLowerCase()==="confirmo"?"active":"cancelled",q.id]];
  });
  const kinds=new Set(found.map(x=>x[0]));
  if(kinds.size>1)z[k]=["disputed","old-"+k];
  else if(found.length)z[k]=found.slice().sort((a,b)=>a[1].localeCompare(b[1]))[0];
 }
 return z;
}
const old=(f,k)=>[f.disputed.includes(k)?"disputed":"active","old-"+k];
function render(f,c,mode){
 const pick=k=>c[k]??old(f,k);
 return Object.fromEntries(keys.map(k=>{
 const another=keys.find(o=>o!==k);
 if(mode==="whole"&&pick(another)[0]==="disputed"&&pick(k)[0]!=="cancelled")return [k,["pending","old-"+k]];
 return [k,pick(k)];
 }));
}
const modes=["whole","localized","labeled"];
const rows=[];for(const order of [0,1])for(const f of fixtures){
 const input=order?f.statements.slice().reverse():f.statements;
 const claims=detect(f,input);
 const expected=render(f,f.resolution,"localized");
 const got={whole:render(f,claims,"whole"),localized:render(f,claims,"localized"),labeled:render(f,f.resolution,"localized")};
 for(const g of Object.values(got))if(JSON.stringify(g).length>192)throw Error("budget");
 rows.push({order,id:f.name,statements:input,expected,got});
}
const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);const metrics=Object.fromEntries(modes.map(m=>[m,{exact:rows.filter(r=>eq(r.expected,r.got[m])).length,pollution:rows.reduce((n,r)=>n+keys.filter(k=>r.got[m][k][0]==="pending"&&r.expected[k][0]!=="pending").length,0),missedSupportedStates:rows.reduce((n,r)=>n+keys.filter(k=>!r.expected[k][1].startsWith("old-")&&!eq(r.expected[k],r.got[m][k])).length,0)}]));
for(const r of rows.filter(r=>!r.order))if(!eq(r.got,rows.find(s=>r.id===s.id&&s.order).got))throw Error("order instability");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
