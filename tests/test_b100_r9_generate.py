import importlib.util
import pathlib
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    'b100_r9_generate', pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'b100_r9_generate.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


class GenerateChecks(unittest.TestCase):
    def test_only_four_config_fields_change(self):
        base = {'seed': 42, 'scale': {'num_profiles': 60, 'instances_per_profile': 1},
                'generation': {'gen_model': 'x', 'sim_model': 'x', 'critic': True, 'temperature': 0.9},
                'difficulty': {'a': 1}}
        cfg = g.make_config(base, 30621470, 8)
        self.assertEqual(cfg['seed'], 30621470)
        self.assertEqual(cfg['scale'], {'num_profiles': 8, 'instances_per_profile': 1})
        self.assertEqual(cfg['generation'], {'gen_model': g.GENERATOR, 'sim_model': g.GENERATOR,
                                             'critic': True, 'temperature': 0.9})
        self.assertEqual(cfg['difficulty'], base['difficulty'])
        self.assertEqual(base['seed'], 42)

    def test_seeds_are_the_approved_ones(self):
        self.assertEqual(g.SEEDS, (30621470, 30691438, 10997018))
        self.assertEqual(g.GENERATOR, 'deepseek-v4-flash')

    def test_hash_and_rows(self):
        with tempfile.TemporaryDirectory() as t:
            p = pathlib.Path(t) / 'f.jsonl'
            p.write_bytes(b'{"a":1}\n\n{"a":2}\n')
            self.assertEqual(g.count_lines(p), 2)
            self.assertEqual(len(g.sha256(p)), 64)


if __name__ == '__main__':
    unittest.main()
