/*
# MAM DEV / Confirmation versus mention in a clause
Frozen 2026-12-18 before run. Additive control for scope binding: a plan key anywhere in a message does not make the entire message a confirmation. Compare lexical entity-only control, whole-message veto, and local positive-evidence rule with conservative subject binding. 24 independently varied synthetic Spanish phrasing fixtures, two replay orders. Paid/real actions are not involved; task answers are only active plan IDs. Cold gates: zero wrong bindings and >=90% recall among answerable examples, at most 192 UTF-8 bytes per reply. Existing 20-case baseline remains unchanged; redeclare support limits. Ordered events, channel and author scope assumed checked upstream for this assay.

Result: entity control 22/48, 18 wrong and 8 missed; global veto 34/48, zero wrong with 14 missed; local rule 46/48, zero wrong and 2 missed, 26/28 recall. Both misses are one time-scoped negation with an implicit update after a colon, replayed in both input orders. The narrower DEV gate passes in synthetic phrasing only; no estimate of production or parsing accuracy; inherited assay remains an independently runnable control. Fixed orders provide repeatability, not independent samples.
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
const rows=[];
for(const order of [0,1]){
const indices=raw.map((_,i)=>i);
if(order)indices.reverse();
for(const i of indices){
 const [sentence,expected]=raw[i];
 const got=Object.fromEntries(["entity","global","local"].map(v=>[v,select(sentence,v)]));
 for(const id of Object.values(got))if(JSON.stringify({id}).length>192)throw Error("budget");
 rows.push({i,order,sentence,expected,got});
}}
const metrics=Object.fromEntries(["entity","global","local"].map(m=>[m,{exact:rows.filter(r=>r.got[m]===r.expected).length,wrong:rows.filter(r=>r.got[m]!==null&&r.expected!==r.got[m]).length,missed:rows.filter(r=>r.got[m]===null&&r.expected!==null).length,answerable:rows.filter(r=>r.expected!==null).length}]));
for(const r of rows.filter(r=>!r.order)){if(JSON.stringify(rows.find(s=>r.i===s.i&&s.order).got)!==JSON.stringify(r.got))throw Error("order");}
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
