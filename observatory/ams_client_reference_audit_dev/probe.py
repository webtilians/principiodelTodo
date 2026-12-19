import asyncio,io,json,os,sys,tempfile
from pathlib import Path
from unittest.mock import patch
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from src.infinito3 import remote_client
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path.cwd()

async def schemas():
 with tempfile.TemporaryDirectory() as work:
  args=StdioServerParameters(command=sys.executable,args=["-m","src.infinito3.mcp_server"],cwd=str(root),
      env={**os.environ,"INFINITO_MEMORY_DB":str(Path(work)/"fixture.db")})
  async with stdio_client(args) as(read,write):
   async with ClientSession(read,write) as client:
    await client.initialize()
    defs={t.name:sorted(t.input_schema.get('properties',{})) for t in (await client.list_tools()).tools}
    async def call(name,arguments):
     return (await client.call_tool(name,arguments)).content[0].text
    subjects=["El catálogo de Marelia conserva la edición violeta bajo la firma de Sol.",
      "El catálogo de Marelia conserva la edición gris bajo la firma de Nube."]
    for s in subjects:
     await call("remember",{"statement":s,"project":"Marelia","kind":"fact"})
    records=json.loads(await call("list_memories_page",{"project":"Marelia"}))["records"]
    assert {r["content"] for r in records}==set(subjects)
    exact=[json.loads(await call("get_memory",{"memory_id":r["id"]})) for r in records]
    assert all(v["found"] and a["id"]==v["memory"]["id"] and a["content"]==v["memory"]["content"] for a,v in zip(records,exact,strict=True))
    absent=json.loads(await call("get_memory",{"memory_id":"00000000-0000-0000-0000-000000000000"}))
    assert not absent["found"] and absent["memory"] is None
    return {f:defs[f] for f in ('recall','get_memory')}|{'exact_records':len(exact),'missing_id_no_substitution':True}

def hook():
 calls=[]
 def post(url,payload,**kwargs):
  if payload['method']=='tools/call':
   p=payload['params'];calls.append({'tool':p['name'],'keys':sorted(p['arguments']),'q':p['arguments']['query']})
  return {'result':{'content':[{'text':'Una memoria ficticia'}]}}
 with patch.object(remote_client,'_load',return_value={'server':'https://placeholder.invalid'}),patch.object(remote_client,'_access',return_value='mock'),patch.object(remote_client,'_post',side_effect=post):
  for key in ('prompt','user_prompt'):
   content='Abre la fuente del catálogo edición 2 con identificador 00000000-0000-0000-0000-000000000000, a fecha del 3 de abril.'
   output=io.StringIO()
   remote_client.context(io.BytesIO(json.dumps({key:content}).encode()),output)
   assert 'Una memoria ficticia' in json.loads(output.getvalue())['hookSpecificOutput']['additionalContext']
  assert len(calls)==2 and all(r['tool']=='recall' and r['keys']==['limit','query'] for r in calls)
  assert len({r['q'] for r in calls})==1 and '00000000' in calls[0]['q']
 return [{k:v for k,v in c.items() if k!='q'} for c in calls]
print(json.dumps({'stdio':asyncio.run(schemas()),'hooks':hook()},ensure_ascii=False,separators=(',',':')))
