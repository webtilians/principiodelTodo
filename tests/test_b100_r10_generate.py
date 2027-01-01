import importlib.util
import pathlib
import unittest

spec = importlib.util.spec_from_file_location(
    'b100_r10_generate', pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'b100_r10_generate.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


class GenerateChecks(unittest.TestCase):
    def test_seeds_and_generator_are_the_approved_ones(self):
        self.assertEqual(g.SEEDS, (74634434, 90623580, 53816282))
        self.assertEqual(g.GENERATOR, 'deepseek-v4-flash')

    def test_config_changes_only_the_declared_fields(self):
        base = {'seed': 42, 'scale': {'num_profiles': 60}, 'generation': {'gen_model': 'x', 'sim_model': 'x', 'critic': True},
                'difficulty': {'bucket_weights': {'short': 0.3, 'medium': 0.32, 'long': 0.32, 'xlong': 0.06}, 'mention_counts': [1]}}
        cfg = g.make_config(base, 74634434, 24)
        self.assertEqual(cfg['seed'], 74634434)
        self.assertEqual(cfg['scale']['num_profiles'], 24)
        self.assertEqual(cfg['difficulty'], base['difficulty'])
        short = g.make_config(base, 74634434, 4, short_only=True)
        self.assertEqual(short['difficulty']['bucket_weights']['short'], 1.0)
        self.assertEqual(short['difficulty']['mention_counts'], [1])
        self.assertEqual(base['seed'], 42)

    def test_hard_negative_categories_and_parser(self):
        self.assertEqual(len(g.HARD_NEGATIVES), 9)
        self.assertEqual(g.parse_messages({'messages': ['too short', 'A real sentence long enough to keep.', 3]}),
                         ['A real sentence long enough to keep.'])
        self.assertEqual(g.parse_messages('nope'), [])


if __name__ == '__main__':
    unittest.main()
