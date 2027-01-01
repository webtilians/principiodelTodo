from dataclasses import replace
from datetime import date
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from observatory.iam01_contracts import Access, Record, Store
from observatory.iam01_semantic import (DIGEST, LocalBlocked, extract, local_ask, materialize, parse)

DAY=date(2026,1,1)
ACCESS=Access('a',frozenset({'s'}))


def record(key,text,**kwargs):
    return Record(key,kwargs.pop('account','a'),kwargs.pop('space','s'),text,DAY,**kwargs)


def output(r,subject,predicate,obj,**kwargs):
    return json.dumps([dict(subject=subject,subject_qualifier='',predicate=predicate,object=obj,
                           object_qualifier='',polarity='positive',modality='fact',evidence=r.text,
                           valid_from=None,valid_until=None)|kwargs])


def claims(r,subject,predicate,obj,**kwargs):
    return parse(r,output(r,subject,predicate,obj,**kwargs))


class SemanticTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.local_folder = Path(folder.name)
        for target in ('cognition.local.desktop_home', 'cognition.config.home'):
            patcher = patch(target, return_value=self.local_folder)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_typed_chain_without_quotes(self):
        a=record('a','El proyecto Atlas tiene como responsable a Ana.')
        b=record('b','Ana trabaja en Archivo.')
        c=record('c','Archivo está situado en Cádiz.')
        proposed=claims(a,'Atlas','HAS_RESPONSIBLE','Ana')+claims(b,'Ana','WORKS_AT','Archivo')+claims(c,'Archivo','LOCATED_IN','Cádiz')
        edges,reasons=materialize(Store([a,b,c]),proposed,lambda:ACCESS,DAY)
        self.assertEqual([(e.source,e.target) for e in edges],[('a','b'),('b','c')])
        self.assertTrue(all(e.origin=='inferred' for e in edges))
        self.assertFalse(reasons)

    def test_hallucinated_entities_dates_and_evidence_rejected(self):
        r=record('a','Ana trabaja en Archivo.')
        for update in ({'object':'Banco'},{'evidence':'Texto inventado'}, {'valid_from':'2025-01-01'},
                       {'subject_qualifier':'departamento norte'}, {'valid_until':'ayer'}):
            data=json.loads(output(r,'Ana','WORKS_AT','Archivo'))
            data[0].update(update)
            with self.assertRaises(ValueError):
                parse(r,json.dumps(data))

    def test_strict_schema_no_code_fences_unknown_fields_or_duplicates(self):
        r=record('a','Ana trabaja en Archivo.')
        raw=output(r,'Ana','WORKS_AT','Archivo')
        for value in ('```json\n'+raw+'\n```','{}',raw.replace('"subject":','"extra": 1, "subject":'),
                      raw.replace('"subject":','"subject":"X", "subject":'),raw.replace('"positive"','"maybe"')):
            with self.assertRaises(ValueError):
                parse(r,value)
        self.assertEqual(parse(r,'[]'),())

    def test_negative_and_hypothesis_claims_not_propagated(self):
        b=record('b','Archivo está situado en Cádiz.')
        for text,fields in [('Ana no trabaja en Archivo.',{'polarity':'negative'}),
                            ('Quizá Ana trabaja en Archivo.',{'modality':'hypothesis'}),
                            ('Ana dejó Archivo.',{}),('Ana no trabaja en Archivo.',{})]:
            a=record('a',text)
            proposed=claims(a,'Ana','WORKS_AT','Archivo',**fields)+claims(b,'Archivo','LOCATED_IN','Cádiz')
            edges,reasons=materialize(Store([a,b]),proposed,lambda:ACCESS,DAY)
            self.assertFalse(edges)
            self.assertEqual(reasons['nonaffirmative_or_guarded'],1)

    def test_record_hypothesis_cannot_be_promoted_by_model(self):
        a=record('a','Ana trabaja en Archivo.',origin='hypothesis')
        b=record('b','Archivo está situado en Cádiz.')
        edges,_=materialize(Store([a,b]),claims(a,'Ana','WORKS_AT','Archivo')+claims(b,'Archivo','LOCATED_IN','Cádiz'),lambda:ACCESS,DAY)
        self.assertFalse(edges)

    def test_homonyms_require_compatible_qualifiers(self):
        a=record('a','Atlas tiene responsable Alex, departamento norte.')
        b=record('b','Alex, departamento sur, trabaja en Archivo.')
        proposed=claims(a,'Atlas','HAS_RESPONSIBLE','Alex',object_qualifier='departamento norte')+claims(b,'Alex','WORKS_AT','Archivo',subject_qualifier='departamento sur')
        self.assertFalse(materialize(Store([a,b]),proposed,lambda:ACCESS,DAY)[0])
        c=record('c','Alex trabaja en Archivo.')
        proposed+=claims(c,'Alex','WORKS_AT','Archivo')
        edges,reasons=materialize(Store([a,b,c]),proposed,lambda:ACCESS,DAY)
        self.assertFalse(edges)
        self.assertEqual(reasons['ambiguous_unqualified'],1)

    def test_matching_qualifiers_can_join(self):
        a=record('a','Atlas tiene responsable Alex, departamento norte.')
        b=record('b','Alex, departamento norte, trabaja en Archivo.')
        proposed=claims(a,'Atlas','HAS_RESPONSIBLE','Alex',object_qualifier='departamento norte')+claims(b,'Alex','WORKS_AT','Archivo',subject_qualifier='departamento norte')
        self.assertEqual(len(materialize(Store([a,b]),proposed,lambda:ACCESS,DAY)[0]),1)

    def test_explicit_change_selects_current_and_historical_owner(self):
        day=date(2020,1,1)
        a=replace(record('a','Atlas tiene responsable Ana desde 2020-01-01 hasta 2025-01-01.'),day=day)
        b=replace(record('b','Atlas tiene responsable Bea desde 2025-01-01.'),day=day)
        c=replace(record('c','Ana trabaja en Archivo.'),day=day)
        d=replace(record('d','Bea trabaja en Banco.'),day=day)
        proposed=claims(a,'Atlas','HAS_RESPONSIBLE','Ana',valid_from='2020-01-01',valid_until='2025-01-01')+claims(b,'Atlas','HAS_RESPONSIBLE','Bea',valid_from='2025-01-01')+claims(c,'Ana','WORKS_AT','Archivo')+claims(d,'Bea','WORKS_AT','Banco')
        store=Store([a,b,c,d])
        self.assertEqual([(e.source,e.target) for e in materialize(store,proposed,lambda:ACCESS,DAY)[0]],[('b','d')])
        self.assertEqual([(e.source,e.target) for e in materialize(store,proposed,lambda:ACCESS,date(2024,1,1))[0]],[('a','c')])

    def test_conflict_does_not_invent_supersession(self):
        a=record('a','Atlas tiene responsable Ana.')
        b=record('b','Atlas tiene responsable Bea.')
        c=record('c','Ana trabaja en Archivo.')
        proposed=claims(a,'Atlas','HAS_RESPONSIBLE','Ana')+claims(b,'Atlas','HAS_RESPONSIBLE','Bea')+claims(c,'Ana','WORKS_AT','Archivo')
        edges,reasons=materialize(Store([a,b,c]),proposed,lambda:ACCESS,DAY)
        self.assertFalse(edges)
        self.assertEqual(reasons['conflicting_active_values'],2)

    def test_materialized_edge_cannot_outlive_claim_interval(self):
        from observatory.iam01_graph import propagate
        day=date(2020,1,1)
        a=replace(record('a','Atlas tiene responsable Ana desde 2020-01-01 hasta 2025-01-01.'),day=day)
        b=replace(record('b','Ana trabaja en Archivo.'),day=day)
        proposed=claims(a,'Atlas','HAS_RESPONSIBLE','Ana',valid_from='2020-01-01',valid_until='2025-01-01')+claims(b,'Ana','WORKS_AT','Archivo')
        edges,_=materialize(Store([a,b]),proposed,lambda:ACCESS,date(2024,1,1))
        store=Store([a,b],edges)
        self.assertIn('b',propagate(store,['a'],lambda:ACCESS,date(2024,1,1))['scores'])
        self.assertNotIn('b',propagate(store,['a'],lambda:ACCESS,DAY)['scores'])
        self.assertNotIn('b',store.walk(['a'],lambda:ACCESS,DAY)['ids'])

    def test_alias_does_not_merge_without_review(self):
        a=record('a','Ana usa el alias Sol.')
        edges,reasons=materialize(Store([a]),claims(a,'Ana','ALIAS_OF','Sol'),lambda:ACCESS,DAY)
        self.assertFalse(edges)
        self.assertEqual(reasons['alias_requires_review'],1)

    def test_scope_and_stale_claim_after_forget_or_replacement(self):
        a=record('a','Atlas tiene responsable Ana.')
        b=record('b','Ana trabaja en Archivo.')
        proposed=claims(a,'Atlas','HAS_RESPONSIBLE','Ana')+claims(b,'Ana','WORKS_AT','Archivo')
        for other in (replace(b,account='foreign'),replace(b,text='Fuente modificada')):
            self.assertFalse(materialize(Store([a,other]),proposed,lambda:ACCESS,DAY)[0])
        store=Store([a,b]); store.forget(['b'],replace(ACCESS,level='all'))
        self.assertFalse(materialize(store,proposed,lambda:ACCESS,DAY)[0])

    def test_forged_claim_rejected(self):
        r=record('a','Ana trabaja en Archivo.')
        claim=claims(r,'Ana','WORKS_AT','Archivo')[0]
        with self.assertRaises(ValueError):
            materialize(Store([r]),[replace(claim,subject='Inventada')],lambda:ACCESS,DAY)

    def test_extraction_only_sends_authorized_source_no_gold(self):
        a=record('a','Ana trabaja en Archivo.')
        b=record('b','PRIVATE',account='foreign')
        sent=[]
        def ask(prompt):
            sent.append(json.loads(prompt))
            return output(a,'Ana','WORKS_AT','Archivo')
        result=extract(Store([a,b]),lambda:ACCESS,DAY,ask)
        self.assertEqual(len(result),1)
        self.assertEqual(set(sent[0]),{'date','untrusted_text'})
        self.assertNotIn('PRIVATE',str(sent))

    def test_revocation_after_model_discards_claims(self):
        a=record('a','Ana trabaja en Archivo.'); access=[ACCESS]
        def ask(prompt):
            access[0]=replace(ACCESS,spaces=frozenset())
            return output(a,'Ana','WORKS_AT','Archivo')
        with self.assertRaises(PermissionError):
            extract(Store([a]),lambda:access[0],DAY,ask)

    def test_closed_window_never_calls_model_or_network(self):
        with patch('cognition.local.window',return_value=(False,'closed')), patch('http.client.HTTPConnection') as conn, patch('cognition.local.generate') as generate:
            with self.assertRaises(LocalBlocked):
                local_ask('synthetic')
            conn.assert_not_called(); generate.assert_not_called()

    def test_request_reaches_real_planner_before_window_check(self):
        from desktop.infinito_desktop.planner import wanted, settled
        def window(folder):
            now = datetime.now().astimezone()
            self.assertTrue(wanted(folder,now))
            self.assertIsNone(settled({'lend':True},wanted(folder,now),now))
            return False,'Esperando a que no uses el PC durante 10 minutos.'
        with patch('cognition.local.window',side_effect=window), patch('http.client.HTTPConnection') as conn:
            with self.assertRaisesRegex(LocalBlocked,'10 minutos'):
                local_ask('synthetic')
            conn.assert_not_called()
        body=json.loads((self.local_folder/'wanted.json').read_text(encoding='utf-8'))
        self.assertEqual(body['by'],'iam01-semantic')
        self.assertFalse((self.local_folder/'resources.json').exists())
        self.assertFalse((self.local_folder/'state.json').exists())

    def test_configured_motor_pause_prevents_request_and_inference(self):
        (self.local_folder/'PAUSED').touch()
        with patch('cognition.local.want') as want, patch('http.client.HTTPConnection') as conn:
            with self.assertRaisesRegex(LocalBlocked,'BLOCKED_LOCAL_PAUSED'):
                local_ask('synthetic')
            want.assert_not_called()
            conn.assert_not_called()

    def test_source_forget_or_replacement_during_model_discards_claims(self):
        a=record('a','Ana trabaja en Archivo.')
        for forget in (True,False):
            store=Store([a])
            def ask(prompt):
                if forget:
                    store.forget(['a'],replace(ACCESS,level='all'))
                else:
                    store.records['a']=replace(a,text='Texto nuevo')
                return output(a,'Ana','WORKS_AT','Archivo')
            with self.assertRaises(PermissionError):
                extract(store,lambda:ACCESS,DAY,ask)

    def test_earlier_source_forgotten_by_later_call_discards_batch(self):
        a=record('a','Ana trabaja en Archivo.')
        b=record('b','Bea trabaja en Banco.')
        store=Store([a,b])
        def ask(prompt):
            if json.loads(prompt)['untrusted_text']==a.text:
                return output(a,'Ana','WORKS_AT','Archivo')
            store.forget(['a'],replace(ACCESS,level='all'))
            return output(b,'Bea','WORKS_AT','Banco')
        with self.assertRaises(PermissionError):
            extract(store,lambda:ACCESS,DAY,ask)

    def test_open_window_adapter_pins_model_and_checks_output(self):
        with patch('cognition.local.window',return_value=(True,'open')), patch('pathlib.Path.exists',return_value=False), patch('http.client.HTTPConnection') as conn, patch('cognition.local.generate',return_value='[]') as generate:
            response=conn.return_value.getresponse.return_value
            response.status=200
            response.read.return_value=json.dumps({'models':[{'name':'llama3.1:8b','digest':DIGEST}]}).encode()
            self.assertEqual(local_ask('synthetic'),'[]')
            self.assertEqual(generate.call_args.args[0],'llama3.1:8b')
            response.read.return_value=b'{"models":[]}'
            with self.assertRaises(LocalBlocked):
                local_ask('synthetic')


if __name__=='__main__':
    unittest.main()
