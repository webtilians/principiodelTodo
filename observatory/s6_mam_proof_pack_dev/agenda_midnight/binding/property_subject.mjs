/*
# DEV: Exact property versus sibling property in event updates
Frozen 2026-12-18 before run. Additive #377 diagnostic only, never touches frozen S1.15 datasets, PR #387, production, or Luna. Replay eight fixture pairs plus eight stress fixtures on synthetic conference logistics. Track an exact property at a correctly located venue; compare same-family gate using source S1.15 patterns pinned at 4fc56e2 with narrower local alias check, and explicit operation-subject binding. Include a separate source/actor identity gate common to all arms. Two replay orders, 192-byte decision/citation cap, high precision gate: zero incorrect assignments and >=90% recall on actionable updates. Check valid sibling facts remain separate: assaying whether they replace the tracked fact here, not whether they should be discarded.

Result at two replay orders: coarse family 28/48 exact, 20 wrong replacements; exact local aliases 42/48 exact, 0 wrong replacements and 6 missed; operation-subject rule 48/48, zero wrong/missed. The final change recognizes explicit “not X but Y”, “X instead of Y”, and “both X and Y” in these constructed phrases. All arms reject the forged actor control; actor authenticity is supplied, not detected. Patterns transcribed from the published experimental policy, not its Python implementation or complete decision path. The alias set and closed syntactic templates are fixtures; no Spanish grammatical parsing claim (Spanish noun pairs are embedded in controlled wording), no Luna/production result. Does not test applying two updates together or deleting unrelated facts. Run node to reproduce all results.
*/
function run(){
const {pairs,stress}={"pairs":[["lunch","dinner"],["comida","cena"],["staff parking","accessible parking"],["guest transport","crew transport"],["english subtitles","spanish subtitles"],["crew insurance","guest insurance"],["rehearsal recording","welcome recording"],["travel expenses","styling"]],"stress":[["lunch","Dinner moved to East Hall instead of lunch",false,true],["lunch","Lunch moved to East Hall instead of dinner",true,true],["lunch","Not lunch but dinner moved to East Hall",false,true],["lunch","Not dinner but lunch moved to East Hall",true,true],["staff parking","Parking moved to East Hall",false,true],["lunch","Both lunch and dinner moved to East Hall",true,true],["crew insurance","Crew insurance moved to East Hall",false,false],["lunch","Dinner was cancelled; lunch moved to East Hall",true,true]]};
const patterns=["styl(?:ing|ist|ists)|makeup|maquillaje|estilismo|estilista","travel|expenses?|mileage|reimbursement|viaje|dietas|desplazamiento","wrap(?:ping|ped)?|envoltorio|envolver|empaquetado","deliver(?:y|ies|ed)?|courier|dropping off|reparto|entrega|envío","translation|interpreting|interpreter|traducción|traduc\\w*|intérprete|idiomas?","record(?:ing|ings|ed)|film(?:ing|ed)|videos?|vídeos?|grab(?:ar|a|an|ación|ado)","insur\\w*|polic(?:y|ies)|póliza|seguro","food|lunch|meals?|dinner|comida|almuerzo|comer\\w*|cena","parking|aparcamiento|estacionamiento","accommodation|hotel|alojamiento","breakfast|desayuno","deposit|depósito|fianza","captions?|subtitles?|subtítulos?","transport|shuttles?|traslado|lanzadera|transporte","prices?|precio|coste|tarifa","payment|pago|invoice|factura"];
const families=patterns.map(x=>RegExp("\\b(?:"+x+")\\b","i"));
const names=[...new Set(pairs.flat())].sort((a,b)=>b.length-a.length);
const exact=s=>names.filter(x=>new RegExp("\\b"+x+"\\b","i").test(s));
const name="East Hall";
const all=[...pairs.flatMap(([t,v])=>[[t,t+" moved to "+name,true,true],[t,v+" moved to "+name,false,true]]),...stress];
function ready(s){
 const annotated=s.replace(name,"[VENUE]");
 const local=annotated.split(/[.!?;,\n]|\b(?:and|but|y|pero|sino)\b/i).find(x=>x.includes("[VENUE]"))??annotated;
 const op=annotated.split(/[.!?;,\n]/).find(x=>x.includes("[VENUE]"))??annotated;
 return [local,op];
}
function property(op){
 let m=op.trim().match(/^(.+?) moved to \[VENUE\](?: instead of .+)?$/i);
 if(!m)return [];
 let sub=m[1].toLowerCase().trim();
 if(sub.startsWith("not ")){
   const pivot=sub.split(" but ");
   if(pivot.length!==2)return [];
   sub=pivot[1];
 }
 if(sub.startsWith("both ")){
   const terms=sub.slice(5).split(" and ");
   return terms.length===2&&terms.every(t=>names.includes(t))?terms:[];
 }
 return names.includes(sub)?[sub]:[];
}
const rows=[];
for(const order of [0,1]){
const ix=all.map((_,i)=>i);
if(order)ix.reverse();
for(const i of ix){
const [track,statement,want,deputy]=all[i];
const [local,operation]=ready(statement);
const x=exact(operation);
const got={
 family:deputy&&families.some(r=>r.test(track)&&r.test(local)),
 exact:deputy&&x.length===1&&x[0]===track,
 subject:deputy&&property(operation).includes(track)
};
for(const value of Object.values(got))if(JSON.stringify({replace:value,id:"fixed-test-id"}).length>192)throw Error("budget");
rows.push({i,order,track,statement,want,got});
}}
const metrics=Object.fromEntries(["family","exact","subject"].map(k=>[k,{right:rows.filter(r=>r.got[k]===r.want).length,falseAccept:rows.filter(r=>r.got[k]&&!r.want).length,missed:rows.filter(r=>!r.got[k]&&r.want).length}]));
for(const r of rows.filter(x=>!x.order))if(JSON.stringify(r.got)!==JSON.stringify(rows.find(s=>s.i===r.i&&s.order).got))throw Error("order instability");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
