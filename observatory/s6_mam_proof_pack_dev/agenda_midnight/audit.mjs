function run(){
const early="2026-12-17",late="2026-12-18",friday="2026-12-18",saturday="2026-12-19",sunday="2026-12-20";
const make=(id, text, patch, later, status, date)=>({id,text,base:{start:early,end:late,posted:null,relative:1,scope:"partes-bici",trusted:true,...patch},later,expect:[status,date]});
const evt=(type,date=null,extra={})=>({id:"B",scope:"partes-bici",trusted:true,seq:2,type,date,...extra});
const cases=[
make("01","Mañana recojo el pedido",{posted:early},[],"active",friday),
make("02","Mañana recojo el pedido",{posted:late},[],"active",saturday),
make("03","Mañana recojo el pedido",{},[],"undated",null),
make("04","Mañana recojo el pedido",{},[evt("confirm",friday)],"active",friday),
make("05","Mañana recojo el pedido",{},[evt("confirm",saturday)],"active",saturday),
make("06","Mañana recojo el pedido",{},[evt("confirm",friday,{scope:"herramientas"})],"undated",null),
make("07","Mañana recojo el pedido",{},[evt("confirm",saturday,{trusted:false})],"undated",null),
make("08","Mañana recojo el pedido",{},[evt("cancel")],"cancelled",null),
make("09","Mañana recojo el pedido",{},[evt("cancel",null,{scope:"herramientas"})],"undated",null),
make("10","Mañana recojo el pedido",{},[evt("correct",sunday)],"active",sunday),
make("11","Mañana recojo el pedido",{start:late},[],"active",saturday),
make("12","Hoy recojo el pedido",{relative:0},[],"undated",null),
make("13","Pasado mañana recojo el pedido",{relative:2,posted:early},[],"active",saturday),
make("14","Mañana recojo el pedido",{},[evt("confirm",sunday)],"undated",null),
make("15","Mañana recojo el pedido",{posted:early},[evt("confirm",saturday)],"active",friday),
make("16","Mañana recojo el pedido",{},[evt("confirm",friday),evt("cancel",null,{seq:3,id:"C"})],"cancelled",null),
make("17","Mañana recojo el pedido",{},[evt("cancel"),evt("correct",sunday,{seq:3,id:"C"})],"cancelled",null),
make("18","Mañana quizá recoja el pedido",{proposal:true},[],"proposal",null),
make("19","Mañana recojo el pedido",{start:"2026-12-31",end:"2027-01-01",posted:"2026-12-31"},[],"active","2027-01-01"),
make("20","Mañana recojo el pedido",{start:"2026-12-31",end:"2027-01-01"},[evt("confirm","2027-01-01")],"active","2027-01-01")];
const date=(d,n)=>{const a=new Date(d+"T12:00:00Z");a.setUTCDate(a.getUTCDate()+n);return a.toISOString().slice(0,10)};
const decode=(events,variant)=>{
const [base,...tail]=events.slice().sort((a,b)=>a.seq-b.seq);
const endpoints=[...new Set((base.posted?[base.posted]:[base.start,base.end]).map(d=>date(d,base.relative)))];
let current=base.proposal?["proposal",null,["A"]]:endpoints.length===1?["active",endpoints[0],["A"]]:variant==="end"?["active",date(base.end,base.relative),["A"]]:["undated",null,["A"]];
for(const e of tail){
 if(!e.trusted||e.scope!==base.scope||current[0]==="cancelled")continue;
 if(e.type==="cancel"){current=["cancelled",null,["A",e.id]];continue;}
 if(e.type==="correct"||(e.type==="confirm"&&endpoints.includes(e.date)))current=["active",e.date,["A",e.id]];
} 
const s=JSON.stringify(current);
if(s.length>192||!/^[[\]A-Za-z0-9",\-]+$/.test(s))throw Error("non-ASCII or budget");
return current;
};
const rows=[];
for(const c of cases)for(const order of [0,1]){
const all=[{seq:1,...c.base},...c.later];if(order)all.reverse();
rows.push({id:c.id,order,expected:c.expect,end:decode(all,"end"),guard:decode(all,"guard")});
}
const match=(got,expect)=>got[0]===expect[0]&&got[1]===expect[1];
const metrics=Object.fromEntries(["end","guard"].map(k=>[k,{exact:rows.filter(r=>match(r[k],r.expected)).length,falseDated:rows.filter(r=>r[k][0]==="active"&&!match(r[k],r.expected)).length}]));
for(const r of rows.filter(r=>r.order===0)){
const next=rows.find(x=>x.id===r.id&&x.order===1);
if(JSON.stringify(r.end)!==JSON.stringify(next.end)||JSON.stringify(r.guard)!==JSON.stringify(next.guard))throw Error("order instability");
}
if(globalThis.process?.argv?.length)console.log(JSON.stringify({metrics,rows},null,2));
return {metrics,rows};
}
run();
