/*
# DEV validation before or after ranked retrieval: can the system commit?
Frozen 2026-12-18. Independent MAM #377 control inspired by S1.16 architecture question, not its frozen bank, not Luna or an LLM simulation. Fixed synthetic ranked scores stand in for opaque rank order only. Compare (post) select rank-1 then reject only with local validations; (pre) prune invalid records then choose rank-1; (certified) direct only if scoped inventory is marked complete and eligible options agree, otherwise return conflict or pending. 18 distinct fictional workshop/cultural scheduling cases × two arrival orders, max one cited source and 192-byte decision. Action identity and verification bits supplied; compare decisions and scope correctness, wrong commits vs abstentions; zero wrong to continue. Cases explicitly include conflicting eligible values, including allowed corroboration of the exact same value. Coverage bit is fixture-supplied, not inferred from retrieval count. No production, URLs or actual actions.

At two replay orders: postcheck 12/36 exact, 8 false commitments, 14 missed current values, 6 missed conflicts. Prefilter + top-one gives 26/36 exact, 10 false commitments, zero missed current values, all 6 conflicts still hidden. Prefilter plus explicit scoped completeness and eligible-value reconciliation yields 36/36 with zero false commitments. Ranking fixture scores are not LLM predictions; the third arm has an added inventory-completeness signal (supplied as truth), not just a reordered validator. It emits conflict without claiming to cite proof when two competing records exist under one-citation cap; not an end-user evidence pack. Next gate: use actual, revision-bound scope completeness and show two provenance pointers on true conflicts. No promotion or comparison to Luna. Run node to reproduce.
*/
function run(){
const item=(id,score,value,patch={})=>({id,score,value,entity:"sala",property:"permiso",actor:true,active:true,retro:false,...patch});
const good=item("a",80,"martes"),same=item("s",75,"martes"),wrong=item("w",98,"jueves",{property:"estilismo"}),outside=item("b",98,"jueves",{entity:"pabellon"}),forged=item("f",97,"jueves",{actor:false}),ended=item("z",99,"jueves",{active:false}),other=item("c",79,"miércoles");
const cases=[
["unique",[good],true,["current","martes"]],
["same-value sources",[same,good],true,["current","martes"]],
["property=[irrelevant top, valid second]",[wrong,good],true,["current","martes"]],
["different room",[outside,good],true,["current","martes"]],
["unauthenticated top",[forged,good],true,["current","martes"]],
["superseded top",[ended,good],true,["current","martes"]],
["eligible disagreement",[other,good],true,["conflict",null]],
["unknown inventory",[good],false,["pending",null]],
["unknown with agreeing visible docs",[same,good],false,["pending",null]],
["unknown with conflicting visible docs",[other,good],false,["conflict",null]],
["only wrong subject",[wrong],true,["pending",null]],
["no records",[],true,["pending",null]],
["within same room partial field",[item("h",92,"jueves",{property:""}),good],true,["current","martes"]],
["ineligible provenance also conflicts locally",[forged,wrong],true,["pending",null]],
["explicit cancellation only",[item("r",86,"cancelado"),ended],true,["current","cancelado"]],
["unverified alternative does not establish a conflict",[item("v",60,"miércoles",{actor:false}),good],true,["current","martes"]],
["two current values and irrelevant rank 1",[wrong,other,good],true,["conflict",null]],
["older effective alongside retroactive note",[item("j",99,"jueves",{retro:true}),good],true,["current","martes"]]];
const modes=["post","pre","certified"];
const rank=rows=>rows.slice().sort((a,b)=>b.score-a.score||a.id.localeCompare(b.id));
const valid=r=>r?.actor&&r.active&&!r.retro&&r.entity==="sala"&&r.property==="permiso";
const choose=(rows,complete,mode)=>{
 const sorted=rank(rows),eligible=sorted.filter(valid);
 const best=mode==="post"?(valid(sorted[0])?sorted[0]:null):eligible[0];
 if(mode==="certified"){
   if(new Set(eligible.map(a=>a.value)).size>1)return ["conflict",null,null]; 
   if(!complete)return ["pending",null,null];
 }
 return best?["current",best.value,best.id]:["pending",null,null];
};
const rows=[];
for(const order of [0,1])for(const [id,records,complete,expected] of cases){
const input=order?records.slice().reverse():records;
const got=Object.fromEntries(modes.map(m=>[m,choose(input,complete,m)]));
for(const result of Object.values(got))if(encodeURIComponent(JSON.stringify(result)).replace(/%[\da-f]{2}/gi,"x").length>192)throw Error("budget");
rows.push({id,order,complete,expected,got});
}
const eq=(a,b)=>a[0]===b[0]&&a[1]===b[1];
const metrics=Object.fromEntries(modes.map(m=>[m,{exact:rows.filter(r=>eq(r.got[m],r.expected)).length,falseCommit:rows.filter(r=>r.got[m][0]==="current"&&!eq(r.got[m],r.expected)).length,missedCurrent:rows.filter(r=>r.expected[0]==="current"&&r.got[m][0]!=="current").length,missedConflict:rows.filter(r=>r.expected[0]==="conflict"&&r.got[m][0]!=="conflict").length}]));
for(const r of rows.filter(r=>!r.order))if(JSON.stringify(r.got)!==JSON.stringify(rows.find(s=>s.id===r.id&&s.order).got))throw Error("order instability");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
