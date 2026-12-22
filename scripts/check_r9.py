"""Source and time controls in the isolated R9 scratch layout."""
import sys
import unittest
sys.path[:0]=['../576e9cf','../mam-s0-claim-replay/scripts']
from b100_r9_scope import Ledger,periods,in_scope
from src.infinito3.engine import CognitiveEngine
from src.infinito3.types import MemoryRecord,MemoryKind

def row(s):
    return MemoryRecord(content=s,kind=MemoryKind.EPISODIC,importance=.75)

class BoundaryChecks(unittest.TestCase):
    def setUp(self):
        self.b=CognitiveEngine().context_builder
        self.b.prune=False
        self.guard=Ledger()

    def read(self,x,arm='Q'):
        p=self.b.build('What do you recall?',memory_candidates=[x],max_tokens=3000)
        clean=self.guard.apply(self.b,p,arm)
        self.assertLessEqual(clean.estimated_tokens,p.estimated_tokens)
        return ' '.join(t.content for t in clean.items)

    date='Forget events from April 2021.'
    job='Delete all my career details.'
    fact='I restored a walnut table'

    def test_reference(self):
        x=row(self.fact+', which happened in April 2021. I grow roses.')
        self.guard.forget(self.date,[x])
        for a in 'OQRS':
            self.assertEqual(self.read(x,a),'I grow roses.')
        for a in 'LP':
            self.assertIn('walnut',self.read(x,a))
        self.assertEqual(self.guard.edges[0][6:9],(1,'date','attached'))

    def test_independent(self):
        for suffix in ['and I moved in April 2021','which she sold in April 2021',
                       'which might happen in April 2021','which never happened in April 2021',
                       'which happened in May 2021','and since April 2021 I like tea']:
            x=row(self.fact+', '+suffix+'.')
            self.guard.forget(self.date,[x])
            self.assertIn('walnut',self.read(x),suffix)
        x=row(self.fact+'; that happened in April 2021.')
        self.guard.forget(self.date,[x])
        self.assertIn('walnut',self.read(x,'S'))

    def test_corroboration(self):
        x=row(self.fact+', and since April 2021 I like tea.')
        y=row(self.fact+' in April 2021.')
        z=row(self.fact+' in May 2021, and since April 2021 I like tea.')
        self.guard.forget(self.date,[x,y,z])
        self.assertIn('walnut',self.read(z))
        self.assertIn('walnut',self.read(x,'R'))
        self.assertNotIn('walnut',self.read(x))
        self.assertTrue(any(e[-1]==y.id for e in self.guard.edges))
        later=row(x.content)
        self.assertIn('walnut',self.read(later))
        self.guard.forget('Forget my address.',[later])
        self.assertFalse(self.guard.edges)
        self.assertNotIn(x.id,self.guard.index)

    def test_role(self):
        x=row('I use a ruler, compass, and pencil in my work. I grow roses.')
        self.guard.forget(self.job,[x])
        for a in 'PQR':
            self.assertEqual(self.read(x,a),'I grow roses.')
        self.assertIn('ruler',self.read(x,'O'))

    def test_personal(self):
        for tail in ['and pencil for my hobby at work','and I went to work',
                     'and my brother uses a pencil at work']:
            x=row('I use a ruler, compass, '+tail+'.')
            self.guard.forget(self.job,[x])
            self.assertIn('ruler',self.read(x))

    def test_clip(self):
        x=row(self.fact+' with '+'fine wood '*110+', which happened in April 2021.')
        self.guard.forget(self.date,[x])
        self.assertIn('walnut',self.read(x,'L'))
        self.assertNotIn('walnut',self.read(x))

if __name__=='__main__':
    unittest.main()
