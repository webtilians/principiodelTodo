/*
# DEV recipient-specific evidence opening, precommitted 2026-12-18
Fictional projects only. Follow-up to SQLite seal; model the contract for a new reader, without accessing any private account or testing permissions on a live target. Compare project-visible current-link shortcut, exact revision + recipient visibility, and exact revision + recipient-scoped completeness/essential-evidence gate. 18 distinct fixtures and two event/row input orders. Cases cover stale link/content, partial packet, revoked/superseded, fully visible conflict, second reader only receiving sources they can view, optional supporting sources, unchanging output when unrelated non-visible sources differ. Identity/permissions and recipient-scope coverage are controlled fixture inputs; no claim to implement real ACL. Gate wrong definitive decisions or unsafe provenance pointer exposure = zero; count clear abstentions. <=192 bytes per response, at most two citations. No user data, third parties, production or active probing.

At two replay orders: project-visible shortcut 6/36 exact, 30 wrong definitive outputs and 14 unsafe pointers; exact reader/source checks 24/36 exact, zero unsafe pointers but 12 wrong definitive outputs; add viewer-scoped coverage and required-source resolution 36/36 exact, zero wrong definitive outputs, zero unsafe pointers, 24 explicit pending outcomes. Scope and permission state are trusted fixture fields, not fetched from a real endpoint. Output unchanged across a paired unavailable-source presence/absence test; not a side-channel audit. The strongest arm never returns explicit 'conflict' on incomplete coverage; a later product decision may allow visibly qualified conflict without implying completeness. No changes to connector, product, or real permissions. Run node to reproduce.
*/
function run(){
const doc=(id,x={})=>({id,rev:1,proof:id+"-v1",scope:"alpha",active:true,visible:true,...x});
const a=doc("A"), b=doc("B"), h=doc("H",{visible:false}), cross=doc("C",{scope:"beta"}), inactive=doc("X",{active:false});
const stale=doc("A",{rev:2,proof:"A-v2"}), bad=doc("B",{proof:"changed"});
const ref=(p,essential=true)=>({id:p.id,rev:p.rev,proof:p.proof,essential});
const F=(id,witness,docs,expected,{status="current",coverage=true,project=true}={})=>({id,packet:{scope:"alpha",status,witness},docs,coverage,project,expected});
const cases=[
F("stable",[ref(a)],[a],["current",["A"]]),
F("stable conflict",[ref(a),ref(b)],[b,a],["conflict",["A","B"]],{status:"conflict"}),
F("scope from duplicate display name",[ref(cross)],[cross],["pending",[]]),
F("access not inherited from editor",[ref(h)],[h],["pending",[]]),
F("current link changed revision",[ref(a)],[stale],["pending",[]]),
F("same revision different proof",[ref(b)],[bad],["pending",[]]),
F("revoked original",[ref(inactive)],[inactive],["pending",[]]),
F("optional hidden",[ref(a),ref(h,false)],[a,h],["current",["A"]]),
F("optional outdated",[ref(b),ref(a,false)],[b,stale],["current",["B"]]),
F("hidden conflict arm",[ref(a),ref(h)],[a,h],["pending",[]],{status:"conflict"}),
F("hidden extra cannot fix incomplete scope",[ref(a)],[a,h],["pending",[]],{coverage:false}),
F("same incomplete scope no hidden extra",[ref(a)],[a],["pending",[]],{coverage:false}),
F("unopened essential ref",[ref(a),ref(b)],[a],["pending",[]]),
F("unopened optional ref",[ref(a),ref(b,false)],[a],["current",["A"]]),
F("all visible but coverage not confirmed",[ref(a),ref(b)],[a,b],["pending",[]],{status:"conflict",coverage:false}),
F("second reader not in project",[ref(a)],[a],["unavailable",[]],{project:false}),
F("empty purported resolution",[],[a,h],["pending",[]]),
F("source packet only optional",[ref(a,false)],[a],["pending",[]])
];
const modes=["shortcut","exact","complete"];
function result(c,mode){
  if(!c.project)return ["unavailable",[]];
  const refs=c.packet.witness;
  if(mode==="shortcut")return [c.packet.status,refs.map(x=>x.id).sort()];
  const matched=refs.filter(x=>c.docs.some(d=>d.id===x.id&&d.rev===x.rev&&d.proof===x.proof&&d.scope===c.packet.scope&&d.active&&d.visible));
  if(!matched.length)return ["pending",[]];
  if(mode==="complete"){
    const need=refs.filter(r=>r.essential);
    if(!c.coverage||!need.length||need.some(r=>!matched.includes(r)))return ["pending",[]];
  }
  return [c.packet.status,matched.map(r=>r.id).sort()];
}
const rows=[];for(const order of [0,1])for(const c of cases){
const input=order?{...c,docs:c.docs.slice().reverse(),packet:{...c.packet,witness:c.packet.witness.slice().reverse()}}:c;
const got=Object.fromEntries(modes.map(m=>[m,result(input,m)]));
let unsafe=Object.fromEntries(modes.map(m=>[m,got[m][1].filter(id=>!c.docs.some(d=>d.id===id&&d.visible&&d.scope===c.packet.scope&&d.active)).length]));
for(const v of Object.values(got))if(JSON.stringify(v).length>192||v[1].length>2)throw Error("budget");
rows.push({id:c.id,order,expected:c.expected,got,unsafe});
}
const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const metrics=Object.fromEntries(modes.map(m=>[m,{exact:rows.filter(r=>eq(r.expected,r.got[m])).length,falseDefinitive:rows.filter(r=>["current","conflict"].includes(r.got[m][0])&&!eq(r.expected,r.got[m])).length,unsafePointers:rows.reduce((n,r)=>n+r.unsafe[m],0),abstentions:rows.filter(r=>r.got[m][0]==="pending").length}]));
for(const r of rows.filter(r=>!r.order))if(!eq(r.got,rows.find(s=>r.id===s.id&&s.order).got))throw Error("order instability");
const available=rows.find(x=>x.id==="hidden extra cannot fix incomplete scope").got.complete;
const absent=rows.find(x=>x.id==="same incomplete scope no hidden extra").got.complete;
if(!eq(available,absent))throw Error("hidden row influence");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
