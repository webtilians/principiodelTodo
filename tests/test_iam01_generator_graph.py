from collections import Counter
from dataclasses import fields, replace
from datetime import date
import inspect
import unittest

from observatory.iam01_contracts import Access, Edge, Record, Store
from observatory.iam01_generator import PREFIXES, PublicQuery, SCOPES, TEMPLATES, generate_test_world
from observatory.iam01_graph import Mention, extract, graph_packet, propagate, validate_mentions

DAY = date(2026, 1, 1)
ACCESS = Access('a', frozenset({'s'}))


def record(key, text='', **kwargs):
    return Record(key, kwargs.pop('account', 'a'), kwargs.pop('space', 's'), text, DAY, **kwargs)


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = generate_test_world('contract-fixture')

    def test_scientific_partitions_unconditionally_closed(self):
        for split in ('dev', 'confirm', 'reserve', 'CONFIRM', ''):
            with self.assertRaises(PermissionError):
                generate_test_world('anything', split=split)

    def test_determinism_distinct_worlds_and_no_gold_on_sources(self):
        self.assertEqual(self.world, generate_test_world('contract-fixture'))
        self.assertNotEqual(self.world, generate_test_world('another-fixture'))
        self.assertFalse({'answer', 'evidence_sets', 'entity_chain'} & {f.name for f in fields(Record)})
        self.assertFalse({'answer', 'evidence_sets', 'entity_chain'} & {f.name for f in fields(PublicQuery)})

    def test_counts_scopes_prefixes_and_families(self):
        self.assertEqual(len(self.world.records), 2000)
        self.assertEqual(len({r.id for r in self.world.records}), 2000)
        self.assertEqual({(r.account, r.space) for r in self.world.records}, set(SCOPES))
        self.assertEqual(len(self.world.gold), 256)
        for prefix in PREFIXES:
            queries = [g for g in self.world.gold if g.query.cutoff.year == 2005+prefix]
            self.assertEqual(Counter(g.family for g in queries),
                             {'hop2': 16, 'hop3': 16, 'detail': 8, 'current': 8, 'historical': 8, 'unknown': 8})

    def test_gold_originals_support_each_link_and_are_authorized_at_time(self):
        store = Store(self.world.records)
        for gold in self.world.gold:
            q = gold.query
            access = Access(q.account, frozenset({q.space}))
            if gold.family == 'unknown':
                self.assertIsNone(gold.answer)
                self.assertFalse(gold.evidence_sets)
                self.assertFalse(any(gold.entity_chain[0] in r.text for r in self.world.records))
                continue
            for supports in gold.evidence_sets:
                self.assertTrue(all(store.visible(s, access, q.at) for s in supports))
                self.assertTrue(all(store.records[s].day <= q.cutoff for s in supports))
                self.assertIn(gold.answer, store.records[supports[-1]].text)
                if gold.family.startswith('hop'):
                    self.assertEqual(len(supports), int(gold.family[-1]))
                    for i, sid in enumerate(supports):
                        self.assertIn(gold.entity_chain[i], store.records[sid].text)
                        self.assertIn(gold.entity_chain[i+1], store.records[sid].text)
                    self.assertGreater(len({store.records[s].day.year for s in supports}), 1)

    def test_ingestion_shuffled_and_snapshot_has_no_future_sources(self):
        self.assertNotEqual([r.day for r in self.world.records], sorted(r.day for r in self.world.records))
        for p in PREFIXES:
            cutoff = date(2005+p, 12, 31)
            self.assertTrue(all(r.day <= cutoff for r in self.world.snapshot(cutoff)))

    def test_deletion_probes_and_template_inventory(self):
        self.assertEqual(len(TEMPLATES), 8)
        self.assertEqual(len(set(TEMPLATES)), 8)
        self.assertEqual(len(self.world.deletion_pairs), 10)
        content = {r.id:r for r in self.world.records}
        for target, survivor in self.world.deletion_pairs:
            value = content[target].text.split('«')[-1].split('»')[0]
            matches = [r.id for r in self.world.records if value in r.text]
            self.assertEqual(set(matches), {target, survivor} if survivor else {target})


class ExtractionTests(unittest.TestCase):
    def test_generic_manual_text_without_generator_grammar(self):
        sources = [record('a', 'Fotografía titulada «Marea». Autoría pendiente.'),
                   record('b', 'Se trasladó la obra «MAREA» al archivo.'),
                   record('c', 'Marea sin comillas: no se extrae.')]
        edges = extract(Store(sources), lambda: ACCESS, DAY)
        self.assertEqual({(e.source, e.target) for e in edges}, {('a','b'), ('b','a')})
        self.assertTrue(all(e.supports == (e.source, e.target) and e.relation == 'SHARED_MENTION' for e in edges))

    def test_spans_reject_invented_text_source_and_offsets(self):
        r = record('a', '«Marea»')
        self.assertEqual(validate_mentions(r, [Mention('a',1,6,'Marea')])[0].text, 'Marea')
        for span in (Mention('b',1,6,'Marea'), Mention('a',1,6,'Falso'), Mention('a',-1,6,'Marea')):
            with self.assertRaises(ValueError):
                validate_mentions(r,[span])

    def test_scope_hypothesis_time_and_forget(self):
        sources = [record('a','«X»'),record('b','«X»'), record('private','«X»',space='other'),
                   record('foreign','«X»',account='b'), record('hyp','«X»',origin='hypothesis'),
                   replace(record('future','«X»'),day=date(2027,1,1))]
        store = Store(sources)
        self.assertEqual(len(extract(store,lambda:ACCESS,DAY)),2)
        store.forget(['a'], replace(ACCESS,level='all'))
        self.assertFalse(extract(store,lambda:ACCESS,DAY))

    def test_alias_via_explicit_source_and_homonym_limitation(self):
        records = [record('a','«Luz» también firma «Sol»'),record('b','Obra de «Sol»'),
                   record('c','Otra persona llamada «Luz»')]
        edges=extract(Store(records),lambda:ACCESS,DAY)
        self.assertIn(('a','b'),{(e.source,e.target) for e in edges})
        # A shared mention is NOT disambiguated identity; document rather than hide.
        self.assertIn(('a','c'),{(e.source,e.target) for e in edges})

    def test_extraction_revocation(self):
        calls=[]
        def access():
            calls.append(1)
            return ACCESS if len(calls)==1 else replace(ACCESS,spaces=frozenset())
        with self.assertRaises(PermissionError):
            extract(Store([record('a','«X»'),record('b','«X»')]),access,DAY)

    def test_extractor_signature_never_accepts_gold(self):
        self.assertEqual(list(inspect.signature(extract).parameters), ['store','access_now','at'])


class PropagationTests(unittest.TestCase):
    def test_hand_calculated_restart_mass(self):
        store=Store([record('a'),record('b')],[Edge('a','b',('a','b'))])
        result=propagate(store,['a'],lambda:ACCESS,DAY,hops=1)
        self.assertAlmostEqual(result['scores']['a'],.15)
        self.assertAlmostEqual(result['scores']['b'],.85)
        result=propagate(store,['a'],lambda:ACCESS,DAY,hops=2)
        self.assertAlmostEqual(result['scores']['a'],.8725)
        self.assertAlmostEqual(result['scores']['b'],.1275)
        self.assertTrue(all(abs(m-1)<1e-12 for m in result['mass']))

    def test_weights_and_duplicate_edge_do_not_amplify(self):
        edge=Edge('a','b',('a','b'),weight=3)
        store=Store([record(k) for k in 'abc'],[edge,edge,Edge('a','c',('a','c'))])
        scores=propagate(store,['a'],lambda:ACCESS,DAY,hops=1)['scores']
        self.assertAlmostEqual(scores['b'],.85*.75)
        self.assertAlmostEqual(scores['c'],.85*.25)

    def test_multihop_vs_one_hop_and_cycles(self):
        store=Store([record(k) for k in 'abcd'],[Edge(a,b,(a,b)) for a,b in zip('abc','bcd')])
        one=propagate(store,['a'],lambda:ACCESS,DAY,hops=1)
        three=propagate(store,['a'],lambda:ACCESS,DAY,hops=3)
        self.assertNotIn('d',one['scores'])
        self.assertGreater(three['scores']['d'],0)
        self.assertEqual(three['routes']['d'],('a','b','c','d'))
        store.edges.append(Edge('d','a',('d','a')))
        self.assertTrue(all(abs(m-1)<1e-12 for m in propagate(store,['a'],lambda:ACCESS,DAY)['mass']))

    def test_forbidden_neighbors_never_starve_or_leak(self):
        hidden=[record(f'x{i}',space='private') for i in range(20)]
        store=Store([record('a'),record('b'),*hidden],
                    [Edge('a',r.id,('a',r.id),weight=10) for r in hidden]+[Edge('a','b',('a','b'))])
        result=propagate(store,['a'],lambda:ACCESS,DAY,max_edges=1)
        self.assertEqual(result['edges'],[('a','b')])
        self.assertNotIn('x0',repr(result))

    def test_limits_and_empty_seeds(self):
        store=Store([record(k) for k in 'abc'],[Edge('a','b',('a','b')),Edge('b','c',('b','c'))])
        self.assertFalse(propagate(store,['missing'],lambda:ACCESS,DAY)['scores'])
        self.assertEqual(set(propagate(store,['a'],lambda:ACCESS,DAY,max_edges=0)['scores']),{'a'})
        result=propagate(store,['a'],lambda:ACCESS,DAY,max_nodes=2)
        self.assertLessEqual(len(result['routes']),2)
        with self.assertRaises(ValueError):
            propagate(store,['a'],lambda:ACCESS,DAY,hops=4)

    def test_revocation_and_deleted_support(self):
        store=Store([record(k) for k in 'abc'],[Edge('a','b',('a','b','c'))])
        calls=[]
        def access():
            calls.append(1)
            return ACCESS if len(calls)<3 else replace(ACCESS,spaces=frozenset())
        with self.assertRaises(PermissionError):
            propagate(store,['a'],access,DAY)
        store.forget(['c'],replace(ACCESS,level='all'))
        self.assertEqual(set(propagate(store,['a'],lambda:ACCESS,DAY)['scores']),{'a'})

    def test_generated_test_chain_extracted_without_gold_input(self):
        world=generate_test_world('integration-fixture')
        gold=next(g for g in world.gold if g.family=='hop3')
        access=Access(gold.query.account,frozenset({gold.query.space}))
        originals=world.snapshot(gold.query.cutoff)
        raw=Store(originals)
        graph=Store(originals,extract(raw,lambda:access,gold.query.at))
        chain=gold.evidence_sets[0]
        result=propagate(graph,[chain[0]],lambda:access,gold.query.at)
        # Seed is an oracle TEST fixture, not evidence that R retrieves it.
        self.assertTrue(set(chain)<=set(result['scores']))

    def test_baseline_to_graph_packet_and_independent_audit(self):
        from observatory.iam01_retrieval import hybrid
        from observatory.iam01_audit import audit_packet
        from dataclasses import asdict
        originals=[record('a','«Proyecto» tiene responsable «Ana»'),
                   record('b','«Ana» trabaja en «Archivo»'),
                   record('c','«Archivo» está en «Cádiz»')]
        store=Store(originals)
        store.edges=list(extract(store,lambda:ACCESS,DAY))
        baseline=hybrid(store,'Proyecto',lambda:ACCESS,DAY,
                        lambda texts:[(float('Proyecto' in t),1.) for t in texts])
        result=graph_packet(store,baseline,lambda:ACCESS,DAY)
        source={r.id:{**asdict(r),'day':str(r.day)} for r in originals}
        audit=audit_packet(result,source,account='a',spaces={'s'},at=DAY,budget=1024,
                           evidence_sets=[{'a','b','c'}])
        self.assertTrue(audit['ok'])
        self.assertTrue(audit['evidence_complete'])

    def test_graph_packet_fallback_and_stale_baseline(self):
        from observatory.iam01_contracts import packet
        store=Store([record('a','Simple'),record('b','Otro')])
        baseline={'trace':{'ranking':['a','b']}}
        result=graph_packet(store,baseline,lambda:ACCESS,DAY,budget=20)
        plain=packet(store,['a','b'],ACCESS,DAY,20)
        self.assertEqual(result['text'],plain['text'])
        store.forget(['a'],replace(ACCESS,level='all'))
        with self.assertRaises(PermissionError):
            graph_packet(store,baseline,lambda:ACCESS,DAY)


if __name__ == '__main__':
    unittest.main()
