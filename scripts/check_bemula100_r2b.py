"""Run with python scripts/check_bemula100_r2b.py from the project root."""
import unittest
from bemula100_r2b import MemoryRecord, MemoryKind, MemoryStatus, apply, index, select


class TestShadowPlan(unittest.TestCase):
    def setUp(self):
        self.rows = {k: MemoryRecord(v, MemoryKind.EPISODIC, 0.6, id=k)
                     for k, v in [('a', 'I like jazz. I swim on Tuesdays, so I need a towel.'),
                                  ('b', 'I cook, since I swim on Tuesdays.'),
                                  ('c', 'I swim on Fridays.')]}
        self.groups = index('scope', self.rows)
        self.n, = [i for i,g in enumerate(self.groups) if len(g)==2]

    def test_scoped_removal(self):
        removed, kept = apply('scope', self.rows, self.groups, {self.n})
        self.assertEqual(set(removed), {'a','b'})
        self.assertIn('I like jazz.', kept['a'])
        self.assertIn('I cook', kept['b'])
        self.assertEqual(kept['c'], self.rows['c'].content)
        self.assertNotIn('Tuesdays', ''.join(kept.values()))
        self.assertIn('Tuesdays', self.rows['a'].content)

    def test_invalid_source(self):
        with self.assertRaises(ValueError):
            apply('other', self.rows, self.groups, {self.n})
        self.rows['a'].status = MemoryStatus.FORGOTTEN
        with self.assertRaises(ValueError):
            apply('scope', self.rows, self.groups, {self.n})
        self.rows['a'].status = MemoryStatus.ACTIVE
        self.rows['a'].content = 'changed'
        with self.assertRaises(ValueError):
            apply('scope', self.rows, self.groups, {self.n})

    def test_unknown_selection(self):
        from unittest.mock import MagicMock
        client = MagicMock()
        create = client._client.chat.completions.create
        create.return_value.choices[0].message.content = '{"forget":[99]}'
        with self.assertRaises(ValueError):
            select(client, 'test', self.groups)
        create.return_value.choices[0].message.content = '{"forget":[1]}'
        self.assertEqual(select(client, 'test', self.groups * 15), {0, 60})
if __name__ == '__main__':
    unittest.main()
