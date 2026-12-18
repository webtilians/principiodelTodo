/*
# DEV — a yes belongs to the exact proposal it answers
Frozen 2026-12-18 before run. Additive #377, successor to guarded_confirmation. Synthetic event proposals with named scopes, dates and conditions; authenticated reply anchor exists in most fixtures, but the live proposal may have changed. Compare matching project/scope only, current proposal revision only, and allow explicit authorised supersession carrying semantically identical literal terms. Current for this test means the latest supplied open proposal, not observed production state. Twenty controlled cases × two event arrival orders, max 192 bytes; require no false approvals, and no loss from still-current direct approvals. Non-applicable versus a fresh approval candidate must be distinguishable to caller; no actuation, real meetings, HTTP, access tests or live inbox. Authority, terms, and provider pointers are fixture inputs. Emit source IDs only for valid approvals.

At two replay orders: matching scope plus authority gave 22/40 exact (18 false); exact live revision gave 38/40 (zero false, two misses); authorized explicit carry under literally unchanged terms gave 40/40. The miss is the same intentionally allowed continuity case in two orders. The canonical term array must exhaust what is material and be compared as part of the authority chain; equality of a display label or an incomplete summary is not enough. The marker checks are fixture data and no real authorization or transition end point was tested. Fixture-only; no actuation, timezone inference, production or interoperability claim. Run node to reproduce.
*/
function run(){
const base={id:"P1",scope:"alpha/room",rev:1,terms:["viernes","17:00","Sala Sur"],action:"confirm",open:true,at:1};
const newer=(patch={})=>({...base,id:"P2",rev:2,at:2,...patch});
const reply=(patch={})=>({id:"R",scope:"alpha/room",anchor:"P1",linked:true,answer:"yes",auth:true,at:3,...patch});
const ex=(name,proposal,r,want)=>({name,proposal,reply:r,want});
const cases=[
ex("same version",[base],reply(),"P1"),
ex("new direct answer",[base,newer({terms:["sábado","17:00","Sala Sur"]})],reply({anchor:"P2"}),"P2"),
ex("old hour answer",[base,newer({terms:["viernes","19:00","Sala Sur"]})],reply(),null),
ex("old date answer",[base,newer({terms:["sábado","17:00","Sala Sur"]})],reply(),null),
ex("old place answer",[base,newer({terms:["viernes","17:00","Sala Este"]})],reply(),null),
ex("identical no explicit carry",[base,newer()],reply(),null),
ex("identical authorized carry",[base,newer({carry:"P1",signed:true})],reply(),"P2"),
ex("identical carry unauthorized",[base,newer({carry:"P1",signed:false})],reply(),null),
ex("different terms despite carry",[base,newer({terms:["viernes","19:00","Sala Sur"],carry:"P1",signed:true})],reply(),null),
ex("new requirement despite carry",[base,newer({terms:[...base.terms,"solo socios"],carry:"P1",signed:true})],reply(),null),
ex("same terms carry refers to another edition",[base,newer({carry:"P0",signed:true})],reply(),null),
ex("source anchor not verified",[base],reply({linked:false}),null),
ex("speaker not authorized",[base],reply({auth:false}),null),
ex("yes to cancel",[base,newer({action:"cancel"})],reply({anchor:"P2"}),null),
ex("latest proposal closed",[base,newer({open:false})],reply(),null),
ex("anchored proposal closed",[newer({at:0,open:false,id:"P1",rev:1}),newer({carry:"P1",signed:true})],reply(),null),
ex("cross-scope same label",[base,newer({scope:"beta/room",rev:1})],reply({anchor:"P2"}),null),
ex("legitimate unrelated newer proposal",[base,newer({scope:"beta/room"})],reply(),"P1"),
ex("new proposal written after reply",[base,newer({at:4})],reply(),null),
ex("affirmation to negative question",[{...base,action:"not-confirm"}],reply(),null)
];
const modes=["scope","revision","carried"];
function choose(c,docs,mode){
 const r=c.reply;
 const current=docs.filter(x=>x.scope===r.scope).slice().sort((a,b)=>b.rev-a.rev||b.at-a.at||a.id.localeCompare(b.id))[0];
 const anchor=docs.find(x=>x.id===r.anchor);
 if(!current?.open||!anchor?.open||!r.linked||!r.auth||r.answer!=="yes"||anchor.scope!==r.scope||anchor.action!=="confirm"||current.action!=="confirm"||anchor.at>=r.at)return null;
 if(mode==="scope")return [current.id,r.id];
 if(anchor.id===current.id&&anchor.rev===current.rev)return [current.id,r.id];
 if(mode==="carried"&&current.carry===anchor.id&&current.signed===true&&current.at<r.at&&JSON.stringify(current.terms)===JSON.stringify(anchor.terms))return [current.id,r.id,anchor.id];
 return null;
}
const rows=[];
for(const order of [0,1])for(const c of cases){
const docs=order?c.proposal.slice().reverse():c.proposal;
const got=Object.fromEntries(modes.map(m=>[m,choose(c,docs,m)]));
for(const a of Object.values(got))if(JSON.stringify(a).length>192)throw Error("budget");
rows.push({id:c.name,order,want:c.want,got});
}
const value=r=>r?.[0]??null;
const metrics=Object.fromEntries(modes.map(m=>[m,{exact:rows.filter(r=>value(r.got[m])===r.want).length,false:rows.filter(r=>r.got[m]&&value(r.got[m])!==r.want).length,missed:rows.filter(r=>!r.got[m]&&r.want!==null).length}]));
for(const r of rows.filter(r=>!r.order))if(JSON.stringify(r.got)!==JSON.stringify(rows.find(s=>r.id===s.id&&s.order).got))throw Error("order instability");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
