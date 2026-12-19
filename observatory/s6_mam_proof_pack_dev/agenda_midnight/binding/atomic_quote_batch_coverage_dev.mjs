// DEV. Typed synthetic claims only. No transport, model, persistence or permissions.
import assert from "node:assert/strict";
const seed={time:"09",venue:"A"};
const e=(id,k,parent,before,value)=>({id,k,parent,before,value});
const a=e("a","time","root","09","10"), b=e("b","time","root","09","11"),
      c=e("c","time","a","10","12"), v=e("v","venue","root","A","B");
const cases=[
 ["independent",[a,v],{},"10|B"],
 ["fork",[a,b],{},"?|A"],
 ["fork plus independent",[a,b,v],{},"?|B"],
 ["single chain",[a,c,v],{},"12|B"],
 ["missing parent",[c,v],{},"?|B"],
 ["scope gap",[a,v],{time:false},"?|B"],
 ["independent scope gap",[a,v],{venue:false},"10|?"],
 ["same event retransmitted",[a,{...a},v],{},"10|B"],
 ["same event different values",[a,{...a,value:"11"},v],{},"?|B"],
 ["fork with a descendant",[a,b,c,v],{},"?|B"],
 ["incomplete input without event",[v],{time:false},"?|B"],
 ["wrong predecessor value",[e("x","time","root","08","10"),v],{},"?|B"],
 ["same value different branches",[a,{...a,id:"other"},c,v],{},"?|B"],
 ["empty and complete",[],{},"09|A"],
];
function sequential(events,k) {
  let id="root",value=seed[k];
  for(const x of events) if(x.k===k&&x.parent===id&&x.before===value) [id,value]=[x.id,x.value];
  return value;
}
function batch(events,k,strict,coverage) {
  if(strict&&coverage[k]===false) return "?";
  const seen=new Map();
  for(const x of events.filter(x=>x.k===k)) {
    const bytes=JSON.stringify(x);
    if(seen.has(x.id)&&seen.get(x.id).bytes!==bytes) return "?";
    seen.set(x.id,{x,bytes});
  }
  let id="root",value=seed[k];
  while(seen.size) {
    const children=[...seen.values()].map(({x})=>x).filter(x=>x.parent===id&&x.before===value);
    if(children.length>1) return "?";
    if(children.length===0) return strict?"?":value;
    const next=children[0]; seen.delete(next.id);
    [id,value]=[next.id,next.value];
  }
  return value;
}
const totals={};
for(const arm of ["sequential","batch","batch_with_coverage"]) {
  const count={checks:0,correct:0,false_definite:0,unrelated_venue_lost:0};
  for(const [name,items,coverage,expected] of cases) for(const events of [items,[...items].reverse()]) {
    const actual=Object.keys(seed).map(k=>arm==="sequential"?sequential(events,k):
      batch(events,k,arm==="batch_with_coverage",coverage));
    const wanted=expected.split("|");
    count.checks++; count.correct+=+(actual.join("|")===expected);
    count.false_definite+=actual.filter((x,i)=>x!=="?"&&x!==wanted[i]).length;
    count.unrelated_venue_lost+=+(wanted[1]==="B"&&actual[1]!=="B");
    if(arm==="batch_with_coverage") assert.equal(actual.join("|"),expected,name);
  }
  totals[arm]=count;
}
console.log(JSON.stringify({scenarios:cases.length,totals}));
