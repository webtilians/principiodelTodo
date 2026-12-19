import asyncio, json, os, re, sys, tempfile
from pathlib import Path
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
root=Path(__file__).parent
repo=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path.cwd()
bank=json.loads((root/'bank.json').read_text())
uuid=r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}'
pattern=re.compile(r'/infinito abrir ('+uuid+r')',re.ASCII)
free=re.compile(r'(?<![0-9a-fA-F])('+uuid+r')(?![0-9a-fA-F])',re.ASCII)
symbols={k:f"00000000-0000-4000-8000-{i:012x}" for i,k in enumerate('ABMEW',1)}
symbols['B']='abcd0000-0000-4000-8000-000000000002'
symbols['BUP']=symbols['B'].upper()
symbols['X']='no-es-id'
get_expected={'exact','missing','error','mismatch'}

def route(origin,body,arm):
 if arm=='uuid':m=free.search(body)
 elif arm=='syntax' or (arm=='intent' and origin=='ui'):m=pattern.fullmatch(body.strip(' \t'))
 else:m=None
 if m:return 'read',m[1].lower()
 if origin=='prompt':return 'search',None
 return ('invalid' if origin=='ui' else 'ignore'),None

async def dispatch(decision,id,reader):
 if decision!='read':return decision,None
 try: result=await reader(id)
 except (TimeoutError,ConnectionError):return 'error',None
 if not isinstance(result,dict):return 'error',None
 if result.get('found') is False:return 'missing',None
 obj=result.get('memory')
 if result.get('found') is not True or not isinstance(obj,dict):return 'error',None
 if obj.get('id')!=id:return 'mismatch',None
 return 'exact',obj['id']

async def scoring(reverse):
 arms=('uuid','syntax','intent')
 scores={a:dict(n=0,outcome=0,false_direct=0,missed_explicit=0,routed=0) for a in arms}
 trace={}
 for i,(origin,template,gold) in (reversed(list(enumerate(bank))) if reverse else enumerate(bank)):
  body=template.format_map(symbols); trace[i]={}
  for a in arms:
   calls=[]
   async def reader(id):
    calls.append(id)
    if id==symbols['M']:return dict(found=False,memory=None)
    if id==symbols['E']:raise TimeoutError
    return dict(found=True,memory=dict(id=symbols['A'] if id==symbols['W'] else id))
   decision,id=route(origin,body,a)
   outcome,returned=await dispatch(decision,id,reader)
   assert calls==([id] if decision=='read' else []) and (returned==id if outcome=='exact' else returned is None)
   s=scores[a]
   s['n']+=1;s['outcome']+=outcome==gold;s['routed']+=bool(calls)
   s['false_direct']+=bool(calls) and gold not in get_expected
   s['missed_explicit']+=(not calls) and gold in get_expected
   trace[i][a]=outcome
 return scores,trace

async def mcp():
 with tempfile.TemporaryDirectory() as work:
  args=StdioServerParameters(command=sys.executable,args=["-m","src.infinito3.mcp_server"],cwd=str(repo),
      env={**os.environ,"INFINITO_MEMORY_DB":str(Path(work)/"fixture.db")})
  async with stdio_client(args) as(read,write):
   async with ClientSession(read,write) as client:
    await client.initialize()
    async def call(name,arguments):
     return (await client.call_tool(name,arguments)).content[0].text
    subjects=["En el proyecto ficticio Palea el acta anterior cita una carpeta violeta.",
      "En el proyecto ficticio Palea el acta posterior cita una carpeta gris."]
    for s in subjects:
     await call("remember",{"statement":s,"project":"Palea"})
    records=json.loads(await call("list_memories_page",{"project":"Palea"}))["records"]
    assert {r['content'] for r in records}==set(subjects)
    calls=[]
    async def read_exact(id):
     calls.append(id)
     return json.loads(await call('get_memory',{'memory_id':id}))
    for r in records:
     cmd=f"/infinito abrir {r['id']}"
     assert await dispatch(*route('ui',cmd,'intent'),read_exact)==('exact',r['id'])
     assert await dispatch(*route('prompt',cmd,'intent'),read_exact)==('search',None)
    assert await dispatch(*route('ui','/infinito abrir '+symbols['M'],'intent'),read_exact)==('missing',None)
    assert calls==[r['id'] for r in records]+[symbols['M']]
    return dict(real_stdio_exact=2,unknown_no_substitution=True,ordinary_prompt_added_calls=0)

scores,tr=asyncio.run(scoring(False))
assert (scores,tr)==asyncio.run(scoring(True))
strict=scores['intent']
passed=strict['n']==strict['outcome'] and strict['false_direct']==strict['missed_explicit']==0
print(json.dumps(dict(scores=scores,trace=tr,pass_gate=passed,local=asyncio.run(mcp())),ensure_ascii=False,sort_keys=True,separators=(',',':')))
