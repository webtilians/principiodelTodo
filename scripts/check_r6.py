"""Scratch checks, run beside R6 scripts in the pinned workspace."""
import sys
import unittest
from dataclasses import replace
sys.path.insert(0,'../576e9cf')
from src.infinito3.engine import CognitiveEngine
from src.infinito3.types import MemoryRecord, MemoryKind
from functools import partial
record=partial(MemoryRecord,kind=MemoryKind.EPISODIC,importance=.7)
from b100_r6_retrieval import Sentences,expand

class ReadChecks(unittest.TestCase):
    def setUp(self):
        self.b=CognitiveEngine().context_builder
        self.b.prune=False
        self.packet=self.b.build('orchids',memory_candidates=[],max_tokens=3000)

    def test_budget(self):
        rows=[record(content='My orchids '+str(i)+' '+'garden '*90) for i in range(60)]
        small,large=expand(self.b,self.packet,Sentences(rows))
        self.assertTrue(0<len(small.items)<=16)
        self.assertTrue(16<len(large.items)<48)
        self.assertTrue(large.estimated_tokens<=3000)
        self.assertEqual(self.b.token_estimator.estimate(large.rendered),large.estimated_tokens)

    def test_forbidden(self):
        p=replace(self.packet,diagnostics={'reason':'forbidden_input'})
        self.assertEqual((p,p),expand(self.b,p,Sentences([record(content='I like orchids')])))

    def test_duplicates(self):
        rows=[record(content='My orchids are blue.') for _ in range(4)]
        self.assertEqual(len(expand(self.b,self.packet,Sentences(rows))[1].items),1)

    def test_existing(self):
        old=record(content='My orchids are blue.')
        p=self.b.build('orchids',memory_candidates=[old],max_tokens=3000)
        q=expand(self.b,p,Sentences([old,record(content='I grow orchids.')]))[1]
        self.assertTrue(p.items and all(x in q.items for x in p.items))
        self.assertEqual(len(q.items),2)

    def test_unrelated(self):
        self.assertEqual((self.packet,self.packet),expand(self.b,self.packet,
                         Sentences([record(content='I prefer running.')])))

if __name__=='__main__':
    unittest.main()