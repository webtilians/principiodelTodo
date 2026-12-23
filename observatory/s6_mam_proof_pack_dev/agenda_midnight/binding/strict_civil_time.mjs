/*
# DEV strict civil-time equality for a confirmation carry
Frozen 2026-12-18. Prior #377 comparator accepted February 30 as March 2. Compare native parse equality with validated calendar/clock fields, then additionally verify stated IANA zone by round-tripping the instant against its declared local wall time. Distinguish invalid from valid but unequal. 18 distinct invented controls, including Madrid spring gap, fall fold, date displays crossing midnight, leap day and out-of-range clock; replay input modes both directions. No implicit local default: absolute offset required. Before applying the comparator in a real proposal, both parties still need verified scope, unchanged non-time terms and explicit authorized carry. Only input parsing/comparison, no real actions or production integration.

At two input orders: native 18/36 and 16 false equalities; strict civil 28/36 and eight false equalities from declared zones; civil + round-trip 36/36 with zero false equalities. Previously pinned material-terms test independently replayed by replacing its Date.parse with this strict civil reader (no extra zone in inherited schema): still 40/40 on its recorded arm and the previously allowed impossible February date is now rejected. Calendar year range deliberately 1900–2200, no named-zone inference without an explicit offset; JS Intl uses host timezone rules. No production, parse of normal messages, or guarantee for all timezone databases. Run node to reproduce new cases.
*/
function run(){
const v=(iso,zone=null)=>({iso,zone});
const m="Europe/Madrid";
const cases=[
["same display",v("2026-03-02T17:00:00+01:00",m),v("2026-03-02T17:00:00+01:00",m),"equal"],
["equivalent UTC",v("2026-03-02T17:00+01:00",m),v("2026-03-02T16:00Z"),"equal"],
["February overflow",v("2026-02-30T17:00:00+01:00",m),v("2026-03-02T17:00:00+01:00",m),"invalid"],
["April overflow",v("2026-04-31T12:00Z"),v("2026-05-01T12:00Z"),"invalid"],
["non-leap February",v("2026-02-29T12:00Z"),v("2026-03-01T12:00Z"),"invalid"],
["true leap",v("2028-02-29T12:00Z"),v("2028-02-29T13:00+01:00"),"equal"],
["midnight display switch",v("2026-09-11T00:15+02:00",m),v("2026-09-10T22:15Z"),"equal"],
["24 hour roll",v("2026-03-02T24:00Z"),v("2026-03-03T00:00Z"),"invalid"],
["minute overflow",v("2026-03-02T12:60Z"),v("2026-03-02T13:00Z"),"invalid"],
["seconds overflow",v("2026-03-02T12:00:60Z"),v("2026-03-02T12:01Z"),"invalid"],
["offset not stated",v("2026-03-02T17:00"),v("2026-03-02T16:00Z"),"invalid"],
["invalid zone",v("2026-03-02T17:00+01:00","Europe/NotMadrid"),v("2026-03-02T16:00Z"),"invalid"],
["spring gap first offset",v("2026-03-29T02:25+01:00",m),v("2026-03-29T01:25Z"),"invalid"],
["spring gap second offset",v("2026-03-29T02:25+02:00",m),v("2026-03-29T00:25Z"),"invalid"],
["fall fold first",v("2026-10-25T02:25+02:00",m),v("2026-10-25T00:25Z"),"equal"],
["fall fold second",v("2026-10-25T02:25+01:00",m),v("2026-10-25T01:25Z"),"equal"],
["fall fold two different instants",v("2026-10-25T02:25+02:00",m),v("2026-10-25T02:25+01:00",m),"different"],
["legal timestamp inconsistent declared zone",v("2026-06-07T17:00+01:00",m),v("2026-06-07T16:00Z"),"invalid"]
];
const modes=["native","civil","zoned"];
const md=/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?(Z|([+-])(\d{2}):(\d{2}))$/;
const formatters=new Map();
function read(x,h){
 if(h==="native"){const n=Date.parse(x.iso);return Number.isFinite(n)?n:null;}
 const p=x.iso.match(md);if(!p)return null;
 const [Y,M,D,H,I,S]=p.slice(1,7).map(Number);const sec=Number.isFinite(S)?S:0;
 if(Y<1900||Y>2200||M<1||M>12||D<1||D>new Date(Date.UTC(Y,M,0)).getUTCDate()||H>23||I>59||sec>59)return null;
 if(p[7]!=="Z"&&(Number(p[9])>14||Number(p[10])>59||(Number(p[9])===14&&Number(p[10])!==0)))return null;
 const n=Date.parse(x.iso);if(!Number.isFinite(n))return null;
 if(h==="zoned"&&x.zone){
  try{
   if(!formatters.has(x.zone))formatters.set(x.zone,new Intl.DateTimeFormat("en-GB",{timeZone:x.zone,year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",second:"2-digit",hourCycle:"h23"}));
   const parts=Object.fromEntries(formatters.get(x.zone).formatToParts(n).map(p=>[p.type,p.value]));
   if(JSON.stringify([Y,M,D,H,I,sec])!==JSON.stringify(["year","month","day","hour","minute","second"].map(v=>Number(parts[v]))))return null;
  }catch{return null;}
 }
 return n;
}
const rows=[];
for(const flip of [false,true])for(const [id,l,r,want] of cases){
const got=Object.fromEntries(modes.map(h=>{
 const [a,b]=(flip?[r,l]:[l,r]).map(x=>read(x,h));
 return [h,a===null||b===null?"invalid":a===b?"equal":"different"];
}));
rows.push({id,flip,want,got});
}
const metrics=Object.fromEntries(modes.map(h=>[h,{exact:rows.filter(r=>r.want===r.got[h]).length,falseEqual:rows.filter(r=>r.want!=="equal"&&r.got[h]==="equal").length}]));
for(const r of rows.filter(r=>!r.flip))if(JSON.stringify(r.got)!==JSON.stringify(rows.find(x=>r.id===x.id&&x.flip).got))throw Error("asymmetry");
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
