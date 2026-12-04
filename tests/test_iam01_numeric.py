from datetime import date
import math
import unittest
from observatory.iam01_contracts import Access, Edge, Record, Store
from observatory.iam01_graph import propagate
from observatory.iam01_retrieval import cosine

class NumericTests(unittest.TestCase):
    def test_large_finite_weights_conserve_mass(self):
        day=date(2026,1,1)
        records=[Record(k,'a','s','x',day) for k in 'abc']
        store=Store(records,[Edge('a','b',('a','b'),1e308),Edge('a','c',('a','c'),1e308)])
        result=propagate(store,['a'],lambda:Access('a',frozenset({'s'})),day,hops=1)
        self.assertAlmostEqual(result['mass'][0],1)
        self.assertAlmostEqual(result['scores']['b'],.425)

    def test_extreme_vector_scales(self):
        for scale in (1e308,1e-300,1.):
            self.assertAlmostEqual(cosine([scale,scale],[scale,scale]),1.)
            self.assertAlmostEqual(cosine([scale,0],[0,scale]),0.)
        self.assertEqual(cosine([0,0],[1,1]),0.)
