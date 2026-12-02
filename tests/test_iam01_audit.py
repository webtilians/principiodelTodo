from copy import deepcopy
from dataclasses import asdict
from datetime import date
import unittest

from observatory.iam01_audit import audit_packet
from observatory.iam01_contracts import Access, Record, Store, packet


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.day = date(2026, 1, 1)
        self.records = [Record(key, 'a', 's', 'Hecho ' + key, self.day) for key in ('x', 'y')]
        self.sources = {r.id: {**asdict(r), 'day': r.day.isoformat()} for r in self.records}
        self.packet = packet(Store(self.records), ['y', 'x'], Access('a', frozenset({'s'})), self.day, 100)

    def audit(self, candidate, **kwargs):
        return audit_packet(candidate, self.sources, account='a', spaces={'s'},
                            at=self.day, budget=100, evidence_sets=[{'x', 'y'}], **kwargs)

    def test_real_packet_and_complete_chain(self):
        self.assertEqual(self.audit(self.packet), {'ok': True, 'findings': [], 'evidence_complete': True})

    def test_mutated_text_never_gets_evidence_credit(self):
        candidate = deepcopy(self.packet)
        candidate['text'] = candidate['text'].replace('Hecho', 'Inventado')
        result = self.audit(candidate)
        self.assertFalse(result['evidence_complete'])
        self.assertIn('source_text_mismatch', result['findings'])

    def test_deleted_or_foreign_sources_fail(self):
        self.assertIn('deleted_source', self.audit(self.packet, forgotten={'x'})['findings'])
        self.sources['x']['account'] = 'other'
        self.assertIn('unauthorized_source', self.audit(self.packet)['findings'])

    def test_budget_and_metadata_tampering(self):
        candidate = deepcopy(self.packet)
        candidate['tokens'] = 1
        self.assertIn('wrong_token_count', self.audit(candidate)['findings'])
        self.sources['x']['valid_until'] = '2026-01-01'
        self.assertIn('invalid_time', self.audit(self.packet)['findings'])

    def test_missing_link_does_not_count_matching_text(self):
        candidate = packet(Store(self.records), ['x'], Access('a', frozenset({'s'})), self.day, 100)
        result = self.audit(candidate)
        self.assertTrue(result['ok'])
        self.assertFalse(result['evidence_complete'])

    def test_unknown_duplicate_and_order(self):
        candidate = deepcopy(self.packet)
        candidate['ids'] = ['y', 'x', 'x']
        result = self.audit(candidate)
        self.assertIn('duplicate_id', result['findings'])
        self.assertIn('noncanonical_order', result['findings'])
        candidate['ids'] = ['missing']
        self.assertIn('unknown_id', self.audit(candidate)['findings'])


if __name__ == '__main__':
    unittest.main()
