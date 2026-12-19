// DEV: fictional changes already classified by an oracle. No provider, API, hashing or deployment.
// Goal: compare the scope of a correction, not the grammar or transport.
import assert from "node:assert/strict";
const target={workspace:"w",account:"acct",chat:"g",message:"m",claim:"time",revision:4,text:"09:00",status:"active"};
const base=[
 target,
 {...target,claim:"venue",text:"Andén 2"},
 {...target,chat:"other",text:"09:00"},
 {...target,account:"other",text:"09:00"},
 {...target,workspace:"other",text:"09:00"},
 {...target,message:"m2",text:"09:00"},
];
const change={workspace:"w",account:"acct",chat:"g",message:"m",claim:"time",before:4,next:5,
              prior:"09:00",action:"correct",value:"10:00",observed:true};
const variants=[
 ["correction",{},[0],"10:00"],
 ["withdrawal",{action:"withdraw",value:null},[0],null],
 ["independent venue",{claim:"venue",prior:"Andén 2",value:"Andén 4"},[1],"Andén 4"],
 ["wrong workspace",{workspace:"unknown"},[]],
 ["wrong account",{account:"unknown"},[]],
 ["wrong chat",{chat:"unknown"},[]],
 ["wrong message",{message:"unknown"},[]],
 ["unknown claim",{claim:"person"},[]],
 ["missing claim",{claim:null},[]],
 ["stale revision",{before:3},[]],
 ["stale copy same revision",{prior:"09:30"},[]],
 ["version gap",{next:6},[]],
 ["unobserved",{observed:false},[]],
 ["intention",{action:"intend"},[]],
 ["hypothesis",{action:"hypothesize"},[]],
 ["withdrawal carries proposed value",{action:"withdraw",value:"10:00"},[]],
 ["empty correction",{value:""},[]],
];
function selected(row,e,arm) {
  if(!["correct","withdraw"].includes(e.action)) return false;
  if(arm==="message") return row.message===e.message;
  if (row.workspace!==e.workspace||row.account!==e.account||row.chat!==e.chat||
      row.message!==e.message||row.claim!==e.claim||row.revision!==e.before) return false;
  if(arm==="identity") return true;
  return e.observed===true && row.status==="active" && row.text===e.prior &&
    Number.isSafeInteger(e.next) && e.next===e.before+1 &&
    (e.action==="withdraw" ? e.value===null : typeof e.value==="string" && e.value.trim().length>0);
}
function apply(rows,e,arm) {
  return rows.map(row=>!selected(row,e,arm)?row:{...row,revision:e.next,text:e.value,
    status:e.action==="withdraw"?"withdrawn":"active"});
}
const totals={};
for(const arm of ["message","identity","guarded"]) {
  const count={checks:0,correct:0,wrongly_changed:0,missed:0};
  for(const order of [base, [...base].reverse()]) {
    for(const [name,opts,indices,value] of variants) {
      const e={...change,...opts}, expected=new Set(indices.map(i=>base[i])), result=apply(order,e,arm);
      const wrong=result.filter((r,i)=>r!==order[i]&&!expected.has(order[i])).length;
      const miss=result.filter((r,i)=>expected.has(order[i])&&(r===order[i]||r.text!==value)).length;
      count.checks++; count.correct+=+(wrong===0&&miss===0);count.wrongly_changed+=wrong;count.missed+=miss;
      if(arm==="guarded") assert.equal(wrong+miss,0,name);
    }
  }
  totals[arm]=count;
}
const revised=apply(base,change,"guarded");
assert.deepEqual(apply(revised,change,"guarded"),revised,"same correction replays silently without state change");
const withdrawn=apply(base,{...change,action:"withdraw",value:null},"guarded");
assert.deepEqual(apply(withdrawn,{...change,before:5,next:6,prior:null},"guarded"),withdrawn,
  "withdrawal is not implicit revival");
console.log(JSON.stringify({totals,withdrawal_replay_controls:2}));
