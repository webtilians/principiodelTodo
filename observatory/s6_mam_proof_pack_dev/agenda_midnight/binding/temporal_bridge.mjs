/*
# MAM DEV / Temporal contrast + implicit confirmed subject
Frozen before run, 2026-12-18. Last polarity assay missed past negation followed by new explicit confirmation without spelling the subject again. Re-run pinned inherited 24 Spanish clauses and independent 20-case workshop confirmation bank, two input orders. Compare pinned clause-local rule; colon-only antecedent inheritance (ablation); narrow temporal bridge requiring a past information-state verb, temporal transition, explicit unqualified confirmation after colon, unique plan in prefix and full-string match. 192 bytes; assess retrieval of valid bindings and false assignment. New candidate must preserve inherited decisions except correcting the prior miss, improve independent exact accuracy and commit zero false bindings. Typed single channel/authorship assumed, no action and no real messages.

Pinned inherited clause matcher is copied verbatim from polarity.mjs at 19f8cb0 (blob 5b83b715...). Result at two replay orders: inherited 46→48/48, no other difference. New workshop cases 22/40 for prior clause parser, 32/40 (four wrong, four missed) for broad inheritance and 34/40 (zero wrong, six missed) for narrow bridge. Three independent remaining omissions: an explicit different plan after the colon (colon is not a clause delimiter for the inherited extractor; the resulting two plan IDs force abstention), a historical anchor 'hasta ayer', and comma rather than colon. The narrow bridge passes this DEV gate, not a production or broad semantic gate. Run node on this file to reproduce the complete output. Cases, including intentionally negative examples, were synthetic.
*/
function run(){
const raw=[
["Confirmo el pedido torno para el viernes","T"],
["El pedido horno queda para el sábado","H"],
["No es para el pedido torno; el viernes sí queda",null],
["No es para el pedido torno; confirmo el pedido horno","H"],
["Confirmo el pedido torno y no confirmo el pedido horno","T"],
["No confirmo el pedido torno y confirmo el pedido horno","H"],
["No confirmo el pedido torno",null],
["No solo confirmo el pedido torno; también confirmo la hora","T"],
["Confirmo el pedido torno; no hace falta llamar","T"],
["Para el pedido horno no confirmo nada",null],
["Se mantiene el pedido torno", "T"],
["¿Confirmo el pedido horno?",null],
["Si confirmo el pedido horno, aviso",null],
["Igual confirmo el pedido horno",null],
["No es para el pedido torno. Ese no queda",null],
["«Confirmo el pedido torno» era un ejemplo",null],
["Lo del pedido torno es historia; se mantiene el pedido horno","H"],
["El pedido torno estaba previsto; ahora no",null],
["Antes no confirmaba el pedido torno; ahora confirmo el pedido torno","T"],
["Confirmo el pedido torno; el pedido horno queda también",null],
["Confirmado: pedido torno", "T"],
["Pedido horno: confirmado", "H"],
["Lo del pedido torno sigue en pie","T"],
["No había novedades del pedido torno hasta hoy: confirmado", "T"]
];
const norm=s=>s.toLowerCase().replace(/«[^»]+»/g,"__cita__");
const entities=s=>[...new Set([...s.matchAll(/\bpedido\s+(torno|horno)\b/g)].map(x=>x[1]==="torno"?"T":"H"))];
const positives=/\b(confirmo|confirmado|se mantiene|queda|sigue en pie)\b/;
const veto=/\b(no(?! solo\b)|nunca|quizá|igual|si|era un ejemplo)\b|[¿?]/;
function select(s,mode){
 const n=norm(s);
 if(mode==="entity")return entities(s.toLowerCase()).length===1?entities(s.toLowerCase())[0]:null;
 if(mode==="global")return positives.test(n)&&!veto.test(n)&&entities(n).length===1?entities(n)[0]:null;
 const clauses=n.split(/\s+y\s+(?=(?:no\s+)?confirmo\b)|[.;]|,(?=\s*(?:pero|ahora)\b)/);
 const found=new Set();
 for(const c of clauses){
   const ids=entities(c);
   if(ids.length===1&&positives.test(c)&&!veto.test(c))found.add(ids[0]);
 }
 return found.size===1?[...found][0]:null;
}
const transfer=[
["No habíamos confirmado el pedido torno hasta hoy: confirmado","T"],
["No se confirmó el pedido horno hasta ahora: confirmado","H"],
["No constaba confirmación del pedido torno hasta hoy: confirmado","T"],
["No había novedades del pedido horno hasta hoy: confirmado","H"],
["No había novedades del pedido horno hasta hoy: quizá confirmado",null],
["No había novedades del pedido torno hasta hoy: no confirmado",null],
["No había novedades del pedido torno hasta hoy: ¿confirmado?",null],
["No es para el pedido torno: confirmado",null],
["El pedido horno era un ejemplo: confirmado",null],
["No había novedades del pedido torno ni del pedido horno hasta hoy: confirmado",null],
["No había novedades del pedido torno hasta hoy: confirmado el pedido horno","H"],
["No había novedades del pedido torno hasta hoy: confirmado, pero podría cambiar",null],
["No había novedades del pedido horno hasta ayer: confirmado","H"],
["No había novedades del pedido torno hasta hoy, confirmado","T"],
["No había información del pedido horno hasta hoy: confirmado","H"],
["No había novedades del pedido torno hasta hoy: confirmado el envío, no el pedido",null],
["Referencia: no había novedades del pedido torno hasta hoy: confirmado",null],
["No había novedades del pedido horno hasta hoy: confirmado (era un ejemplo)",null],
["Pedido torno: confirmado","T"],
["No había novedades del pedido torno hasta hoy: confirmado.","T"]
];
const broad=s=>{
 const halves=norm(s).split(":");
 if(halves.length!==2||!/^\s*confirmado[.!]?\s*$/.test(halves[1]))return null;
 const ids=entities(halves[0]);return ids.length===1?ids[0]:null;
};
const narrow=s=>{
 const m=norm(s).trim().match(/^no (?:había (?:novedades|información)|habíamos confirmado|se confirmó|constaba confirmación) (?:del |el )?pedido (torno|horno) hasta (?:hoy|ahora):\s*confirmado\.?$/);
 return m?m[1]==="torno"?"T":"H":null;
};
const cases=[...raw.map(([s,e])=>["inherited",s,e]),...transfer.map(([s,e])=>["transfer",s,e])];
const rows=[];
for(const order of [0,1]){
const ix=cases.map((_,i)=>i);if(order)ix.reverse();
for(const i of ix){
const [group,s,e]=cases[i];const before=select(s,"local");
const got={before,broad:before??broad(s),narrow:before??narrow(s)};
if(Object.values(got).some(id=>JSON.stringify({id}).length>192))throw Error("budget");
rows.push({i,group,order,s,expected:e,got});
}}
const outputs={};
for(const g of ["inherited","transfer"]){
const r=rows.filter(x=>x.group===g);
outputs[g]=Object.fromEntries(["before","broad","narrow"].map(v=>[v,{exact:r.filter(x=>x.got[v]===x.expected).length,bad:r.filter(x=>x.got[v]!==null&&x.got[v]!==x.expected).length,missed:r.filter(x=>x.got[v]===null&&x.expected!==null).length}]));
}
if(rows.some(r=>JSON.stringify(r.got)!==JSON.stringify(rows.find(s=>r.i===s.i&&r.order!==s.order).got)))throw Error("order instability");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({outputs,rows},null,2));
return {outputs,rows};
}
run();
