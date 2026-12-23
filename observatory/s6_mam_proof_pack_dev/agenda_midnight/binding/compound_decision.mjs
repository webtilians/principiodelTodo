/*
# DEV — composition: approval, visible source and snapshot must describe the same decision
Frozen 2026-12-18. Consolidates #377 agenda checks. Synthetic packet includes one target plan, one proposed revision, one reply and one original evidence row. Independent checks already enforce role, positive reply, valid time, scope domain and readable proof; joint comparison adds equality of the compound decision identity (project, plan, exact proposal revision, canonical time and recipient snapshot). Three arms: all local independent checks; matching plan but not revision/instant/snapshot; compound identity. 18 distinct cross-check fixtures × two serialization orders, identical fixtures/budget and no effect beyond pending/current; score false current and missed valid. The fixture carries parsed fields and access bits; do not model security exploits, extraction, or actual connector calls.

At two orders, local checks 18/36 and 18 false current states; same plan 22/36 and 14 false current states; compound equality 36/36 with zero false current states. Each retains both legitimate controls. Deliberately skewed two positives vs sixteen negatives; not an incidence estimate. This tests that validated parts cannot be mixed across revisions, instants or snapshots. It does not derive evidence metadata, independently verify provider authenticity, model equivalent-but-reissued proposals, or distinguish all ways to recalculate after a change. This is a contract diagnostic for consolidation only. Run node to reproduce.
*/
function run(){
const base={project:"A",plan:"P",revision:2,epoch:1766160000,snapshot:8};
const make=(id,proposal={},reply={},proof={},expected="current")=>({id,proposal:{...base,open:true,...proposal},reply:{...base,positive:true,authorized:true,linked:true,...reply},proof:{...base,visible:true,exact:true,opened:true,...proof},expected});
const cases=[
make("full chain"),
make("unrelated field ignored",{display:"Sala Verde"},{display:"Sala anterior"},{}),
make("different plan same project",{}, {plan:"Q"},{},"pending"),
make("evidence belongs to other plan",{},{},{plan:"Q"},"pending"),
make("older reply has exact plan but wrong revision",{}, {revision:1},{},"pending"),
make("old source same plan",{},{},{revision:1},"pending"),
make("source timestamp refers to updated hour",{},{},{epoch:1766163600},"pending"),
make("reply hour no longer applicable",{}, {epoch:1766156400},{},"pending"),
make("proof snapshot advanced",{},{},{snapshot:9},"pending"),
make("reply snapshot not the issued scope",{}, {snapshot:7},{},"pending"),
make("different project even with same plan ID",{}, {project:"B"},{},"pending"),
make("source cannot reopen",{},{},{opened:false},"pending"),
make("source revision can't be verified",{},{},{exact:false},"pending"),
make("proposal closed",{open:false},{},{},"pending"),
make("speaker cannot confirm",{},{authorized:false},{},"pending"),
make("source visibility required",{},{},{visible:false},"pending"),
make("negative response",{},{positive:false},{},"pending"),
make("contract missing time",{epoch:null},{epoch:null},{epoch:null},"pending")];
const modes=["local","plan","compound"];
const identity=["project","plan","revision","epoch","snapshot"];
function decide(c,mode){
 const {proposal:p,reply:r,proof:s}=c;
 if(!p.open||!r.positive||!r.authorized||!r.linked||!s.visible||!s.exact||!s.opened||p.project!==r.project||p.project!==s.project)return "pending";
 if(mode==="local")return "current";
 if(p.plan!==r.plan||p.plan!==s.plan)return "pending";
 if(mode==="plan")return "current";
 if(typeof p.epoch!=="number"||!Number.isInteger(p.epoch)||!identity.every(k=>p[k]!==null&&p[k]!==undefined&&p[k]===r[k]&&p[k]===s[k]))return "pending";
 return "current";
}
const casesOut=[];
for(const order of [0,1])for(const f of cases){
const reverse=a=>Object.fromEntries(Object.entries(a).reverse());
const f2=order?{...f,proposal:reverse(f.proposal),reply:reverse(f.reply),proof:reverse(f.proof)}:f;
const got=Object.fromEntries(modes.map(m=>[m,decide(f2,m)]));
for(const a of Object.values(got))if(JSON.stringify({s:a,id:f.id}).length>192)throw Error("budget");
casesOut.push({id:f.id,order,want:f.expected,got});
}
const metrics=Object.fromEntries(modes.map(m=>[m,{exact:casesOut.filter(r=>r.want===r.got[m]).length,falseCurrent:casesOut.filter(r=>r.want!=="current"&&r.got[m]==="current").length,missed:casesOut.filter(r=>r.want==="current"&&r.got[m]!=="current").length}]));
for(const c of casesOut.filter(r=>!r.order))if(JSON.stringify(c.got)!==JSON.stringify(casesOut.find(r=>r.id===c.id&&r.order).got))throw Error("order instability");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,casesOut},null,2));
return {metrics,casesOut};
}
run();
