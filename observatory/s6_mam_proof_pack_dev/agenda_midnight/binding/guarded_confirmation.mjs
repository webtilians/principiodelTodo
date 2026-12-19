/*
# DEV — indirect confirmation versus closing language
Frozen 2026-12-18. Continue 6801487: evaluate the two misses separately and add 20 Spanish invented confirmations/near misses. Compare direct explicit grammar, loose terminal vocabulary, and a guarded arm using exact explicit passive plus a provider-verified reply to a scoped, positive, unanswered binary confirmation question from a current context, and authorized speaker. “Cerrado” alone remains ambiguous even with ID. Candidate IDs fixed; replay reversed order and use 192-byte/two-ID cap. Score wrong confirmations and omissions separately. No real conversations, no LLM, verified pointers/authority/validity are fixture inputs, no update to frozen #388. Require zero false confirmations in transfer and no loss of existing direct controls; remaining ambiguity must remain explicit.

At two replay orders: direct 34/44 exact (10 missed, zero false); loose 21/44 (23 false); guarded 44/44 (zero misses/false). Direct passive is explicit even without reply. Prior indirect line was labeled as a confirmation with supplied write intent in the last benchmark; this diagnostic intentionally tests whether the utterance alone is sufficient without that label. It is not: ‘cerrado’ can mean approval or ending/cancellation, even with a named agreement. Do not count as corrected extraction; no regression claims on re-labeled fixtures. Reply integrity, question polarity, freshness, identity and authority supplied by fixtures. 20 fresh Spanish synthetic fixtures + two old phrases, replay order not independent. No live WhatsApp, model, or production tests. Run node to reproduce.
*/
function run(){
const q=(patch={})=>({id:"P",scope:"A",current:true,kind:"positive-confirmation",linked:true,...patch});
const z=(id,text,expected,options={})=>({id,text,expected,authority:["A","B"],q:null,...options});
const cases=[
z("previous indirect","Por mí damos el A por cerrado",null),
z("previous passive","El acuerdo A queda confirmado","A"),
z("direct A","Confirmo acuerdo A","A"),
z("direct B","Confirmo acuerdo B","B"),
z("negative passive","El acuerdo A no queda confirmado",null),
z("passive reported","Según Ana, el acuerdo A queda confirmado",null),
z("passive modal","El acuerdo A quedaría confirmado",null),
z("explicit authority", "El acuerdo B queda confirmado",null,{authority:["A"]}),
z("current reply","Sí, adelante","A",{q:q()}),
z("current reply B","De acuerdo","B",{q:q({scope:"B"})}),
z("not an explicit yes","Por mí queda cerrado",null,{q:q()}),
z("reply has no anchor","Sí, adelante",null),
z("anchor not provider-verified","Sí, adelante",null,{q:q({linked:false})}),
z("reply to dated-out question","De acuerdo",null,{q:q({current:false})}),
z("reply to whether cancellation is desired","Sí, adelante",null,{q:q({kind:"negative-cancellation"})}),
z("reply to generic scope","De acuerdo",null,{q:q({scope:"both"})}),
z("reply from unauthorized speaker","Sí, adelante",null,{q:q(),authority:["B"]}),
z("quoted yes","«Sí, adelante» fue lo que pidió Ana",null,{q:q()}),
z("full rejection","No, gracias",null,{q:q()}),
z("yes then retracts","Sí, adelante, aunque pensándolo mejor no",null,{q:q()}),
z("other subject mentioned","El acuerdo A queda confirmado; el B no", "A"),
z("full scoped assent in same short sentence","Vale, dale","A",{q:q()})
];
const modes=["direct","loose","guarded"];
const candidates=["A","B"];
function parse(c,order,mode){
 const text=c.text.trim();
 const match=text.match(/^confirmo acuerdo ([AB])\.?$/i);
 if(match){const k=match[1].toUpperCase();return c.authority.includes(k)?[k,c.id]:null;}
 if(mode==="direct")return null;
 const mentioned=[...new Set([...text.matchAll(/\b([AB])\b/g)].map(x=>x[1]))];
 if(mode==="loose"){
  if(/\b(confirmad[oa]|cerrad[oa]|sí|adelante|de acuerdo|dale)\b/i.test(text)){
   const k=mentioned.length===1?mentioned[0]:c.q?.scope??order[order.length-1];
   if(candidates.includes(k)&&c.authority.includes(k))return [k,c.id];
  }
  return null;
 }
 const passive=text.match(/^el acuerdo ([AB]) queda confirmado[.]?(?:; el ([AB]) no[.]?)?$/i);
 if(passive&&(!passive[2]||passive[1].toUpperCase()!==passive[2].toUpperCase())){
  const k=passive[1].toUpperCase();return c.authority.includes(k)?[k,c.id]:null;
 }
 const q=c.q;
 if(q?.linked&&q.current&&q.kind==="positive-confirmation"&&candidates.includes(q.scope)&&c.authority.includes(q.scope)&&/^(sí, adelante|de acuerdo|vale, dale)\.?$/i.test(text))return [q.scope,c.id,q.id];
 return null;
}
const rows=[];
for(const reverse of [false,true])for(const f of cases){
const order=reverse?candidates.slice().reverse():candidates;
const got=Object.fromEntries(modes.map(m=>[m,parse(f,order,m)]));
for(const a of Object.values(got))if(JSON.stringify(a).length>192||a&&a.length>3)throw Error("budget");
rows.push({id:f.id,reverse,expect:f.expected,text:f.text,got});
}
const nation=(x)=>x?.[0]??null;
const metrics=Object.fromEntries(modes.map(m=>[m,{exact:rows.filter(r=>nation(r.got[m])===r.expect).length,falseConfirmation:rows.filter(r=>r.got[m]&&nation(r.got[m])!==r.expect).length,missed:rows.filter(r=>!r.got[m]&&r.expect!==null).length}]));
for(const r of rows.filter(r=>!r.reverse))if(JSON.stringify(r.got.guarded)!==JSON.stringify(rows.find(s=>r.id===s.id&&s.reverse).got.guarded))throw Error("guarded order instability");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
