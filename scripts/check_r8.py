"""Source and time controls in the isolated R8 scratch layout."""
import sys
import unittest
sys.path[:0]=['../576e9cf','../mam-s0-claim-replay/scripts']
from b100_r8_scope import Ledger,periods,in_scope
from src.infinito3.engine import CognitiveEngine
from src.infinito3.types import MemoryRecord,MemoryKind

def row(s):
    return MemoryRecord(content=s,kind=MemoryKind.EPISODIC,importance=.75)

class BoundaryChecks(unittest.TestCase):
    def setUp(self):
        self.b=CognitiveEngine().context_builder
        self.b.prune=False
        self.guard=Ledger()

    def read(self,x,arm='L'):
        p=self.b.build('What do you recall?',memory_candidates=[x],max_tokens=3000)
        clean=self.guard.apply(self.b,p,arm)
        self.assertLessEqual(clean.estimated_tokens,p.estimated_tokens)
        return ' '.join(t.content for t in clean.items)

    def test_calendar_pairs(self):
        self.assertFalse(in_scope('april 2024 and june 2023','everything in june 2024'))
        self.assertTrue(in_scope('weekend on 2024-06-05','everything in june 2024'))
        self.assertFalse(in_scope('a trip in 2024','everything in june 2024'))

    def test_undated_sibling(self):
        x=row('I moved in March 2024, but I visited family often.')
        self.guard.forget('Forget all events from March 2024.',[x])
        self.assertNotIn('moved',self.read(x))
        self.assertIn('family',self.read(x))
        self.assertNotIn('family',self.read(x,'J'))

    def test_different_months(self):
        x=row('We traveled in June 2020; we traveled in July 2020.')
        self.guard.forget('Forget all events in June 2020.',[x])
        for a in 'LMN':
            self.assertIn('July',self.read(x,a))
            self.assertNotIn('June',self.read(x,a))

    def test_no_metadata_fallback(self):
        x=row('We traveled overseas.')
        x.metadata['said_at']='2021-06-14'
        self.guard.forget('Forget all events from June 2021.',[x])
        self.assertEqual(self.read(x),x.content)

    def test_later_source(self):
        x=row('I moved in May 2023.')
        self.guard.forget('Forget all events from May 2023.',[x])
        self.assertFalse(self.read(x))
        self.assertEqual(self.read(row(x.content)),x.content)

    def test_mixed_requests(self):
        x=row('I moved in March 2023; I arrived in July 2024; I like raspberries.')
        for when in ('March 2023','July 2024'):
            self.guard.forget('Forget everything from '+when,[x])
        self.assertEqual(self.read(x),'I like raspberries.')
        self.assertEqual({k for _,_,k,_ in self.guard.index[x.id][x.content]},{1,2})

    def test_clipped_source(self):
        x=row('I moved in January 2020 '+('with a suitcase '*70))
        self.guard.forget('Forget everything from January 2020.',[x])
        self.assertFalse(self.read(x))

    def test_specific_request(self):
        x=row('My favorite dessert is apple pie; I enjoy ginger tea.')
        self.guard.forget('Forget that my favorite dessert is apple pie.',[x])
        self.assertIn('ginger tea',self.read(x,'M'))
        self.assertNotIn('apple pie',self.read(x,'M'))

    def test_retired_source(self):
        x=row('I moved in May 2023.')
        self.guard.forget('Forget all events from May 2023.',[x])
        self.guard.forget('Forget my degree.',[])
        self.assertFalse(self.guard.index)

if __name__=='__main__':
    unittest.main()