function run(){
const families=["exact","revision","independent","missing","changed","cross-stream"];
const no=(x)=>x??"";
const rowsFor=(family,line)=>{
const body=(s)=>"linea "+line+" incidencia parada "+s;
const row=(id,t,msg,need,options={})=>({id,t,body:body(msg),origin:"operador",stream:"incidencias",event:id,rev:"1",auth:true,need,...options});
const a=row("A",1,"desvio via norte","A");
const b=row("B",2,"andén alternativo abierto","B");
const replay=(target,id,t,over={})=>({...target,id,t,...over});
switch(family){
case "exact":return [a,b,replay(a,"C",3),replay(a,"D",4)];
case "revision":return [a,b,replay(a,"C",3,{rev:"2",need:"C"}),replay(a,"D",4,{rev:"2",need:"C"})];
case "independent":return [a,b,replay(a,"C",3,{origin:"concesionaria",need:"C"}),replay(a,"D",4)];
case "missing":return [a,b,replay(a,"C",3,{event:null}),replay(a,"D",4,{auth:false})];
case "changed":return [a,b,replay(a,"C",3,{body:body("desvio via sur"),need:"C"}),replay(a,"D",4)];
case "cross-stream":return [a,b,replay(a,"C",3,{stream:"accesibilidad",need:"C"}),replay(a,"D",4)];
}};
const tokens=s=>s.toLowerCase().split(/\s+/);
const bytes=s=>encodeURIComponent(s).replace(/%[\da-f]{2}/gi,"x").length;
const width=224;
const search=(r,q)=>tokens(q).filter(w=>tokens(r.body).includes(w)).length;
const itemKey=r=>r.auth&&r.origin&&r.stream&&r.event&&r.rev ? JSON.stringify([r.origin,r.stream,r.event,r.rev,r.body]) : null;
const args=globalThis.process?.argv??[];
const pack=r=>{const {need,...record}=r;const s=JSON.stringify(record);if(bytes(s)+1>width)throw Error("row overflow");return s+" ".repeat(width-bytes(s)-1)+"\n";};
const methods=["all","hybrid","body","keyed"];
const results=[];
for(const family of families)for(let l=1;l<=4;l++)for(const order of [0,1])for(const cap of [448,672]){
const line="T"+l;const fixtures=rowsFor(family,line);
const rows=order?fixtures.slice().reverse():fixtures.slice();
const targets=new Set(fixtures.map(r=>r.need));
const q="linea "+line+" incidencia parada"; 
const ranked=rows.sort((a,b)=>search(b,q)-search(a,q)||b.t-a.t||a.id.localeCompare(b.id));
const resultsByArm={};
for(const method of methods){
const seen=new Set(), candidates=[];
for(const row of ranked){
const key=method==="body"?row.body:method==="keyed"?itemKey(row):null;
if(key&&seen.has(key))continue;
if(key)seen.add(key);
candidates.push(row);
}
const chosen=method==="all"?candidates:candidates.slice(0,cap/width);
const length=bytes(chosen.map(pack).join(""));
if(method!=="all"&&length>cap)throw Error("overflow");
const found=new Set(chosen.map(r=>r.need));
resultsByArm[method]={ids:chosen.map(r=>r.id),useful:found.size,complete:found.size===targets.size,bytes:length,suppressed:ranked.length-candidates.length,wrongReduction:targets.size-new Set(candidates.map(x=>x.need)).size};
}
results.push({family,cap,line,order,max:targets.size,arms:resultsByArm});
}
const aggregated={};
for(const cap of [448,672])for(const family of [...families,"total"]){
const group=results.filter(r=>r.cap===cap&&(family==="total"||r.family===family)); 
aggregated[cap+"-"+family]={max:group.reduce((n,r)=>n+r.max,0),trials:group.length,arms:Object.fromEntries(methods.map(m=>[m,["useful","complete","suppressed","wrongReduction"].map(k=>group.reduce((n,r)=>n+Number(r.arms[m][k]),0))]))};
}
for(const r of results.filter(r=>!r.order)){
const second=results.find(s=>s.order&&s.family===r.family&&s.line===r.line&&s.cap===r.cap);
if(JSON.stringify(r.arms)!==JSON.stringify(second.arms))throw Error("order instability");
}
if(args.length)console.log(JSON.stringify({aggregated,results},null,2));
return {aggregated,results};
}
run();
