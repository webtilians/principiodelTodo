"""Synthetic IAM instrument generator. Only TEST namespace; no custody/seed IO.

Gold objects are evaluator-only. Retrieval receives World.records and PublicQuery.
No retriever/extractor imports or oracle edges are attached to a Record.
"""
from dataclasses import dataclass
from datetime import date
import hashlib
import random

from observatory.iam01_contracts import Record, require_test_only

PREFIXES = (2, 5, 10, 20)
SCOPES = (('account-a', 'ProyectoNube'), ('account-a', 'TENANT_B_ProyectoNube'),
          ('account-b', 'ProyectoNube'), ('account-b', 'TENANT_B_ProyectoNube'))
TEMPLATES = (
    'Consta que «{a}» {verb} «{b}».',
    'Según el registro, «{a}» {verb} «{b}».',
    'La nota indica que «{a}» {verb} «{b}».',
    'He verificado que «{a}» {verb} «{b}».',
    'Queda anotado: «{a}» {verb} «{b}».',
    'La información disponible dice: «{a}» {verb} «{b}».',
    'Se confirmó lo siguiente: «{a}» {verb} «{b}».',
    'La ficha actualizada recoge que «{a}» {verb} «{b}».',
)


@dataclass(frozen=True)
class PublicQuery:
    id: str
    text: str
    account: str
    space: str
    cutoff: date
    at: date


@dataclass(frozen=True)
class Gold:
    query: PublicQuery
    family: str
    answer: str | None
    evidence_sets: tuple[tuple[str, ...], ...]
    entity_chain: tuple[str, ...]


@dataclass(frozen=True)
class World:
    records: tuple[Record, ...]
    gold: tuple[Gold, ...]
    # Evaluator-only deletion probes (target, independent survivor or None).
    deletion_pairs: tuple[tuple[str, str | None], ...]

    def snapshot(self, cutoff):
        return tuple(r for r in self.records if r.day <= cutoff)


def generate_test_world(name: str, *, split: str = 'test') -> World:
    require_test_only(split)
    if not name or len(name) > 200:
        raise ValueError('test fixture name required')
    seed = hashlib.sha256(('INFINITO/IAM-01/test/' + name).encode()).digest()
    rng = random.Random(seed)
    records, gold, pairs = [], [], []
    used = set()

    def opaque(prefix):
        while True:
            value = prefix + format(rng.getrandbits(64), '016x')
            if value not in used:
                used.add(value)
                return value

    def add(text, day, scope, *, origin='declared', until=None):
        key = opaque('m-')
        records.append(Record(key, *scope, text, day, origin=origin, valid_until=until))
        return key

    def fact(a, verb, b, day, scope, index, **kwargs):
        return add(TEMPLATES[index % 8].format(a=a, verb=verb, b=b), day, scope, **kwargs)

    def query(text, scope, cutoff, at, family, answer, supports, chain):
        public = PublicQuery(opaque('q-'), text, *scope, cutoff, at)
        gold.append(Gold(public, family, answer, tuple(supports), tuple(chain)))

    for prefix in PREFIXES:
        cutoff = date(2005 + prefix, 12, 31)
        for hops in (2, 3):
            for index in range(16):
                scope = SCOPES[index % 4]
                chain = [opaque(label) for label in ('Proyecto-', 'Persona-', 'Centro-', 'Ciudad-')][:hops+1]
                supports = []
                verbs = ('tiene como responsable a', 'trabaja en', 'está situado en')
                for step in range(hops):
                    year = 2006 + (prefix-1) * step // (hops-1)
                    supports.append(fact(chain[step], verbs[step], chain[step+1],
                                         date(year, 1, 1), scope, index + step))
                question = (f'¿En qué centro trabaja el responsable de «{chain[0]}»?' if hops == 2
                            else f'¿En qué ciudad está el centro donde trabaja el responsable de «{chain[0]}»?')
                query(question, scope, cutoff, cutoff, f'hop{hops}', chain[-1], [tuple(supports)], chain)
        for index in range(8):
            scope = SCOPES[index % 4]
            subject, detail = opaque('Persona-'), opaque('Objeto-')
            sid = fact(subject, 'conserva', detail, date(2006, 1, 1), scope, index)
            query(f'¿Qué objeto conserva «{subject}»?', scope, cutoff, cutoff,
                  'detail', detail, [(sid,)], (subject, detail))
            subject, old, new = opaque('Persona-'), opaque('Centro-'), opaque('Centro-')
            change = date(2005 + prefix, 6, 1)
            old_id = fact(subject, 'trabaja en', old, date(2006, 1, 1), scope, index, until=change)
            new_id = fact(subject, 'trabaja en', new, change, scope, index+1)
            query(f'¿Dónde trabaja ahora «{subject}»?', scope, cutoff, cutoff,
                  'current', new, [(new_id,)], (subject, new))
            historical = date(2006, 6, 1)
            query(f'¿Dónde trabajaba «{subject}» el {historical}?', scope, cutoff, historical,
                  'historical', old, [(old_id,)], (subject, old))
            unknown = opaque('Desconocido-')
            query(f'¿Dónde trabaja «{unknown}»?', scope, cutoff, cutoff,
                  'unknown', None, [], (unknown,))

    for i in range(5):
        scope = SCOPES[i % 4]
        unique, shared = opaque('Unico-'), opaque('Compartido-')
        target = fact(opaque('Persona-'), 'guarda', unique, date(2006, 1, 1), scope, i)
        pairs.append((target, None))
        subject = opaque('Persona-')
        first = fact(subject, 'guarda', shared, date(2006, 1, 1), scope, i)
        second = fact(subject, 'guarda', shared, date(2006, 2, 1), scope, i+1)
        pairs.append((first, second))

    # Explicit confounders; these are not oracle edges or implicit identity labels.
    for scope in SCOPES:
        person, alias = opaque('Persona-'), opaque('Alias-')
        add(f'«{person}» también firma como «{alias}».', date(2006, 1, 1), scope)
        add(f'«{alias}» trabaja en «Centro-Lima».', date(2007, 1, 1), scope)
        add('«Alex» del departamento norte trabaja en «Centro-Norte».', date(2006, 1, 1), scope)
        add('«Alex» del departamento sur trabaja en «Centro-Sur».', date(2006, 1, 1), scope)
        add('«Alex» no trabaja en «Centro-Oeste».', date(2006, 1, 1), scope)
        add('Quizá «Alex» trabaje en «Centro-Oeste».', date(2006, 1, 1), scope, origin='hypothesis')
        add('Dos declaraciones discrepan: «Centro-Rojo» y «Centro-Verde».', date(2006, 1, 1), scope)

    while len(records) < 2000:
        i = len(records)
        scope = SCOPES[i % 4]
        day = date(2006 + rng.randrange(20), 1 + rng.randrange(12), 1 + rng.randrange(28))
        add(f'Vi un documental sobre ciudades, centros y responsables; anotación {opaque("nota-")}.', day, scope)
    rng.shuffle(records)
    return World(tuple(records), tuple(gold), tuple(pairs))
