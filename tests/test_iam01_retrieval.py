from dataclasses import replace
from datetime import date
import hashlib
import math
from pathlib import Path
import tempfile
import unittest

from observatory.iam01_contracts import Access, Record, Store
from observatory.iam01_retrieval import LocalVectors, bm25, cosine, hybrid, terms

DAY = date(2026, 1, 1)
ACCESS = Access('alice', frozenset({'main'}))


def row(key, text, account='alice'):
    return Record(key, account, 'main', text, DAY)


class RetrievalTests(unittest.TestCase):
    def vectors(self, texts):
        return [(float('bicicleta' in text or 'ciclismo' in text),
                 float('casa' in text)) for text in texts]

    def test_normalization_and_bm25_reference_value(self):
        self.assertEqual(terms('ÁRBOL_42: Málaga'), ['arbol', '42', 'malaga'])
        actual = bm25('gato', {'a': 'gato gato', 'b': 'perro perro'})
        expected = math.log(2) * 2 * 2.2 / (2 + 1.2)
        self.assertAlmostEqual(actual['a'], expected)
        self.assertEqual(actual['b'], 0)

    def test_bm25_empty_and_length_penalty(self):
        self.assertEqual(bm25('', {}), {})
        scores = bm25('gato', {'a': 'gato', 'b': 'gato uno dos tres'})
        self.assertGreater(scores['a'], scores['b'])
        self.assertEqual(bm25('x', {'a': ''}), {'a': 0})

    def test_semantics_can_find_lexically_disjoint_evidence(self):
        store = Store([row('a', 'Practico ciclismo'), row('b', 'Mi casa')])
        result = hybrid(store, 'bicicleta', lambda: ACCESS, DAY, self.vectors)
        self.assertEqual(result['trace']['semantic_ids'][0], 'a')
        self.assertIn('a', result['ids'])

    def test_permission_filter_precedes_embedding_and_statistics(self):
        store = Store([row('a', 'ciclismo'), row('foreign', 'SECRET', 'bob')])
        seen = []
        def vectors(texts):
            seen.extend(texts)
            return self.vectors(texts)
        result = hybrid(store, 'bicicleta', lambda: ACCESS, DAY, vectors)
        self.assertNotIn('SECRET', seen)
        self.assertNotIn('foreign', repr(result))
        self.assertEqual(result['trace']['lexical_scored'], 1)

    def test_revocation_during_embedding_discards_everything(self):
        store = Store([row('a', 'ciclismo')])
        access = [ACCESS]
        def vectors(texts):
            access[0] = replace(ACCESS, spaces=frozenset())
            return self.vectors(texts)
        with self.assertRaises(PermissionError):
            hybrid(store, 'bicicleta', lambda: access[0], DAY, vectors)

    def test_forget_has_no_stale_search_cache(self):
        store = Store([row('a', 'ciclismo'), row('b', 'casa')])
        hybrid(store, 'bicicleta', lambda: ACCESS, DAY, self.vectors)
        store.forget(['a'], replace(ACCESS, level='all'))
        seen = []
        def vectors(texts):
            seen.extend(texts)
            return self.vectors(texts)
        result = hybrid(store, 'bicicleta', lambda: ACCESS, DAY, vectors)
        self.assertNotIn('a', result['ids'])
        self.assertNotIn('ciclismo', seen)

    def test_grid_budget_and_labels_keep_originals(self):
        store = Store([row('a', 'casa'), row('b', 'ciclismo')])
        store.labels.assign('a', ['tema/subtema'], 'test', 'fake')
        for k in (20, 60):
            for count in (50, 100):
                for rerank in (False, True):
                    result = hybrid(store, 'casa', lambda: ACCESS, DAY, self.vectors,
                                    budget=20, k=k, candidates=count, rerank=rerank, labels=True)
                    self.assertLessEqual(result['tokens'], 20)
                    self.assertNotIn('tema/subtema', result['text'])

    def test_invalid_vectors_fail_instead_of_silent_fallback(self):
        for a, b in (([], []), ([1], [1, 2]), ([float('nan')], [0])):
            with self.assertRaises(ValueError):
                cosine(a, b)
        store = Store([row('a', 'ciclismo')])
        with self.assertRaises(ValueError):
            hybrid(store, 'q', lambda: ACCESS, DAY, lambda texts: [])

    def test_empty_scope_never_calls_model(self):
        def forbidden(texts):
            raise AssertionError('model must not run')
        result = hybrid(Store([row('a', 'x')]), 'q',
                        lambda: replace(ACCESS, spaces=frozenset()), DAY, forbidden)
        self.assertEqual(result['ids'], [])

    def test_model_requires_complete_matching_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                LocalVectors(folder, {})
            hashes = {}
            for name in LocalVectors.FILES:
                Path(folder, name).write_bytes(b'fixture')
                hashes[name] = hashlib.sha256(b'fixture').hexdigest()
            hashes['pieces.txt'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                LocalVectors(folder, hashes)


if __name__ == '__main__':
    unittest.main()
