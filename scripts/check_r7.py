"""Synthetic checks of R7 sentence masks, independent of the DEV benchmark."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
import sys
sys.path.insert(0,'../576e9cf')
from src.infinito3.engine import CognitiveEngine
from src.infinito3.types import MemoryRecord, MemoryKind
from b100_r7_scope import Mask,dates,focus

def row(s):
    return MemoryRecord(content=s,kind=MemoryKind.EPISODIC,importance=.7)

class Scope(unittest.TestCase):
    def setUp(self):
        self.b=CognitiveEngine().context_builder
        self.b.prune=False
        self.m=Mask()

    def output(self,rows,level):
        p=self.b.build('What do you recall?',memory_candidates=rows,max_tokens=3000)
        clean=self.m.apply(self.b,p,level)
        self.assertLessEqual(clean.estimated_tokens,p.estimated_tokens)
        return ' '.join(x.content for x in clean.items)

    def test_sibling(self):
        x=row('My favorite fruit is papaya. I collect old maps.')
        self.m.forget('Forget my favorite fruit is papaya.',[x])
        for k in (1,2,3):
            self.assertEqual(self.output([x],k),'I collect old maps.')

    def test_new_source(self):
        x=row('My favorite fruit is papaya.')
        self.m.forget('Forget my favorite fruit is papaya.',[x])
        self.assertEqual(self.output([x],1),'')
        self.assertIn('papaya',self.output([row(x.content)],1))

    def test_category(self):
        x=row('I have a prescription. The train is blue.')
        self.m.forget('Please forget all my health information.',[x])
        self.assertIn('prescription',self.output([x],1))
        self.assertEqual(self.output([x],2),'The train is blue.')

    def test_temporal(self):
        x=row('I traveled in May 2020. I traveled in June 2020.')
        self.m.forget('Forget events from May 2020.',[x])
        self.assertEqual(self.output([x],2),'I traveled in June 2020.')

    def test_short_prefix(self):
        x=row('My favorite fruit is papaya '+('because it tastes good '*50))
        self.m.forget('Forget my favorite fruit is papaya because it tastes good.',[x])
        self.assertEqual(self.output([x],1),'')

    def test_contrast(self):
        self.assertEqual(focus('Update: green tea, not orange soda.'),'orange soda.')

    def test_purge(self):
        x=row('My favorite fruit is papaya.')
        self.m.forget('Forget my favorite fruit is papaya.',[x])
        self.m.forget('Forget my favorite movie.',[])
        self.assertNotIn(x.id,self.m.hidden)

if __name__=='__main__':
    unittest.main()
