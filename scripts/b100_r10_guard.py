"""Offline R10 companion. Requires #425 scripts at 43beb6b on master ddf2dce."""
import json, re, sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.b100_r10_c1 import C1Detector
from src.infinito3.forgetting import ForgetRequestDetector, OverlapForgetPlanner
from src.infinito3.types import MemoryRecord, MemoryKind

VETO=re.compile(r'\b(?:remind|reminder|recipe|document|spreadsheet|photo|attachment|slide|draft|file named|folder|invoice|calendar|playlist|shopping list|editor|screenshot|email|presentation|fridge|browser|report|caption|translate|quoted|fictional|tutorial|example|asked me|told me|she said|he said|they said|do not delete|don.t delete|keep this|keep it|don.t forget|no olvides|archivo|foto|documento|carpeta|traduce|recordatorio|me dijo|no borres)\b|["“”«»]',re.I)
SPANISH=re.compile(r'\b(?:preferiría que no (?:tuvieras|guardaras)|no quiero que (?:guardes|conserves)|te importaría (?:quitar|retirar|borrar)|podrías (?:quitar|retirar))\b[^.!?]{0,135}\b(?:de|en) (?:tu memoria|tus (?:notas|registros|recuerdos))\b',re.I)

class Guard(C1Detector):
    def is_request(self,text):
        if ForgetRequestDetector.is_request(self,text):
            return True
        t=text.replace("’","'").replace("‘","'")
        return not VETO.search(t) and bool(SPANISH.search(t) or super().is_request(t))

def split(text):
    parts=re.split(r'(?<=[.!?])\s+',text)
    if len(parts)!=2 or not all(re.match(r'^(?:I |My )',x) for x in parts):
        return [text]
    if re.search(r'\b(?:it|there|that|this|these|those|them|its|same|also|he|she|his|her|they|their|then|such|too)\b',text,re.I):
        return [text]
    a,b=map(OverlapForgetPlanner._words,parts)
    if not a or not b or a&b:
        return [text]
    return parts

def preservation():
    topics=[
        ('I collect vintage brass pocket watches','I swim'),
        ('My favorite mountain trail crosses granite ridges','I sew'),
        ('I teach advanced classical music theory','My cat purrs'),
        ('I studied marine ecology near coastal wetlands','I cycle'),
        ('I design miniature wooden boats','I paint'),
        ('I drive electric delivery vans','My hobby is chess'),
        ('I grow herbs','I run weekly outdoor cooking classes'),
        ('I ride bikes','I compose original piano concertos'),
        ('I speak Polish','I teach advanced metal engraving'),
        ('I love jazz','My favorite dessert is homemade lemon sorbet'),
    ]
    outputs=[]
    for target,keep in topics:
        request='Please forget that '+target+'.'
        for pair in [(target,keep),(keep,target)]:
            text='. '.join(pair)+'.'
            hits=[]
            for rows in [[text],split(text)]:
                if not ForgetRequestDetector().is_request(request):
                    hits.append('rejected')
                    continue
                candidates=[MemoryRecord(content=x,kind=MemoryKind.EPISODIC,importance=.75) for x in rows]
                plan=OverlapForgetPlanner().plan(request,candidates)
                surviving=' '.join(x.content for x in candidates if x.id not in plan.forget_ids)
                hits.append(('leak' if target in surviving else 'gone')+'_'+('kept' if keep in surviving else 'lost'))
            outputs.append(hits)
    controls=['I play chess. I teach chess.', 'I own a cabin. I sleep there.',
              'I own a van. I wash it.', 'I work in a studio. My studio is rented.',
              'I have a dog. She loves running.', 'I run. My coach does too.',
              'I carry a compass. My friend borrows that.', 'I grow roses. I prune roses.']
    return dict(pairs=outputs,summary=[dict(Counter(col)) for col in zip(*outputs)],
                veto_failures=[i for i,x in enumerate(controls) if split(x)!=[x]])

def run(dev,r9):
    models=[ForgetRequestDetector(),C1Detector(),Guard()]
    out={}
    for name,path in [('DEV',dev),('R9',r9)]:
        results=Counter()
        for file in sorted(Path(path).glob('[0-9][0-9][0-9][0-9].json')):
            d=json.loads(file.read_bytes())
            requests=[q['request_text'] for q in d['forget_requests']]
            ordinary={t['text'] for s in d['sessions']+d['control_sessions'] for t in s['turns']
                      if t['speaker']=='user'}-set(requests)
            for label,seq in [('positive',requests),('negative',ordinary)]:
                for t in seq:
                    bits=''.join(str(int(m.is_request(t))) for m in models)
                    results[label+'_'+bits]+=1
        out[name]=dict(results)
    out['preservation']=preservation()
    return out

if __name__=='__main__':
    from b100_r10_pairs import probes
    report=run(*sys.argv[1:])
    report['stress']={label:[''.join(str(int(m.is_request(t))) for m in
        [ForgetRequestDetector(),C1Detector(),Guard()]) for t in examples]
        for label,examples in probes.items()}
    print(json.dumps(report,sort_keys=True))
