/*
# MAM DEV / Agenda confirmation without supplied plan identity
Frozen 2026-12-18 before run. Spanish fictional workplace messages. Previous agenda_midnight assumed true plan identity supplied. Hold date parsing and source/author authentication fixed here; compare last relevant active plan versus explicit work-order identifier, a unique adjacent alias allowing up to a single typo (tested separately), or an authenticated provider reply pointer. A source from another conversation must never close or date a plan, and a bare confirmation with no verified pointer or explicit identifier is not enough. Compare variants last, exact, typo on same input/192 bytes. Twenty terms or structural cases (reversed delivery order as replay control). False binding means wrong plan or accepting where expected null. Gate zero false binding for promotion to next DEV step; report missed bindings and provenance constraints separately. No production, no semantic or real client evaluation.

# Result
20 distinct cases x two orders; order invariant. Last active plan: 4/40 exact, 36 false assignments. Exact IDs/aliases and authenticated replies: 36/40 exact, 2 false assignments (one unique negated mention), 2 misses (one unique typo). Permitting that typo: 36/40 exact, 4 false assignments (adds a different external alias), zero misses. Both fail the zero false binding gate. The corpus deliberately overrepresents structural hazards and is not an estimate of real incidence. Calendar resolution, user-level authorization, correct provider reply metadata and episode extraction are outside this run. Node prints the complete typed-result record.
*/
function run(){
const base=[{id:"OT-701",alias:"torno",seq:1,room:"R",open:true},{id:"OT-702",alias:"taladro",seq:2,room:"R",open:true},{id:"OT-703",alias:"horno",seq:3,room:"R",open:true},{id:"OT-799",alias:"torno",seq:4,room:"S",open:true},{id:"OT-704",alias:"caldera",seq:5,room:"R",open:false}];
const trials=[
["ID antigua","La OT-701 queda para el viernes","OT-701"],
["alias inequívoco","El pedido taladro queda para el viernes","OT-702"],
["alias más reciente","El pedido horno queda para el viernes","OT-703"],
["alias de otra sala","Confirmo la OT-799 para el viernes",null],
["confirmación sin sujeto","Perfecto, el viernes",null],
["respuesta anclada","Sí, el viernes","OT-701",{reply:"OT-701",replyVerified:true}],
["puntero no validado","Confirmado para el viernes",null,{reply:"OT-701"}],
["puntero cruza sala","Confirmado para el viernes",null,{reply:"OT-799",replyVerified:true}],
["puntero y texto en conflicto","Confirmo la OT-702 para el viernes",null,{reply:"OT-701",replyVerified:true}],
["puntero y texto de acuerdo","Confirmo la OT-702 para el viernes","OT-702",{reply:"OT-702",replyVerified:true}],
["dos órdenes","OT-701 u OT-702, el viernes, a ver",null],
["dos alias","El pedido torno o el pedido horno, el viernes, a ver",null],
["alias compartido salas","El pedido torno, para el viernes","OT-701"],
["activo cerrado","El pedido caldera, para el viernes",null],
["error único genuino","El pedido taladr, para el viernes","OT-702"],
["error ambiguo","El pedido orno, para el viernes",null],
["referencia a alias externo","El pedido taladros, para el viernes",null],
["mención negada","No es para el pedido torno; el viernes sí queda",null],
["autor no autenticado","Confirmo la OT-703 para el viernes",null,{auth:false}],
["referencia global inexistente","Confirmo la OT-705 para el viernes",null]
];
const distance1=(a,b)=>{
 if(a===b)return true;if(Math.abs(a.length-b.length)>1)return false;
 const [s,l]=a.length<=b.length?[a,b]:[b,a];
 for(let i=0;i<l.length;i++) if(s===l.slice(0,i)+l.slice(i+1)||s.length===l.length&&s.slice(0,i)===l.slice(0,i)&&s.slice(i+1)===l.slice(i+1))return true;
 return false;
}
function choose(rows,note,mode){
 const opts=rows.filter(p=>p.room===note.room&&p.open);
 if(!note.auth)return null;
 if(mode==="last")return opts.slice().sort((a,b)=>b.seq-a.seq)[0]?.id??null;
 const ids=[...new Set((note.text.match(/\bOT-\d{3}\b/g)??[]))];
 const aliases=[...new Set([...note.text.toLowerCase().matchAll(/\bpedido\s+([a-z]+)\b/g)].map(x=>x[1]))];
 if(ids.length>1||aliases.length>1)return null;
 let explicit=null;
 if(ids.length){explicit=opts.find(p=>p.id===ids[0])?.id??null;if(!explicit)return null;}
 if(aliases.length){
   const exact=opts.filter(p=>p.alias===aliases[0]);const found=exact.length||mode==="exact"?exact:opts.filter(p=>distance1(p.alias,aliases[0]));
   if(found.length!==1||explicit&&explicit!==found[0].id)return null;
   explicit=found[0].id;
 }
 if(note.replyVerified){
   const pointer=opts.find(p=>p.id===note.reply);
   if(!pointer||explicit&&pointer.id!==explicit)return null;
   return pointer.id;
 }
 return explicit;
}
const rows=[];for(const t of trials)for(const order of [0,1]){
const [id,msg,expect,opts]=t;
const note={text:msg,room:"R",auth:true,...opts};
const input=order?base.slice().reverse():base;
const got=Object.fromEntries(["last","exact","typo"].map(m=>[m,choose(input,note,m)]));
for(const v of Object.values(got)) if(JSON.stringify({id:v}).length>192)throw Error("budget");
rows.push({id,order,expect,got});
}
const metrics=Object.fromEntries(["last","exact","typo"].map(m=>[m,{exact:rows.filter(r=>r.expect===r.got[m]).length,falseBinding:rows.filter(r=>r.got[m]!==null&&r.expect!==r.got[m]).length,missed:rows.filter(r=>r.got[m]===null&&r.expect!==null).length}]));
for(const r of rows.filter(r=>r.order===0))if(JSON.stringify(r.got)!==JSON.stringify(rows.find(s=>s.id===r.id&&s.order===1).got))throw Error("order instability");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
