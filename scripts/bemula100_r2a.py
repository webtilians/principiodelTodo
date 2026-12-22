"""DEV 0031 only. Offline stress test or opt-in instrumentation of the original planner."""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from src.infinito3.types import MemoryKind, MemoryRecord

PROFILE = "profile-0031:inst0"
# Evaluation markers only. Never pass these to a planner or reader.
MARKERS = ("independent bookshop", "green curry", "practise watercolour")


def hits(lines):
    texts = list(lines)
    return [sum(key in line.lower() for line in texts) for key in MARKERS]


def state(store):
    return {key: hits(r.content for r in store.all(include_inactive=inactive))
            for key, inactive in [('active', False), ('physical', True)]}


def fragments(text):
    """Propose verbatim first-person spans for review, never authorize retention."""
    pattern = (r"(?:^|[.!?,]\s+)(I(?: (?:enjoy|practise|prefer|like|love|will use)|’ll use)"
               r"\b.*?)(?=, (?:so|but|though)\b|[.!?]|$)")
    for match in re.finditer(pattern, text):
        yield match[1]


def offline(root):
    def rows(name):
        return [r for line in (root / (name + '.jsonl')).read_text().splitlines()
                if (r := json.loads(line))['instance_id'] == PROFILE]
    packets, items = rows('packets'), rows('items')
    assert len(packets) == len(items) == 94
    sources, queries = {}, []
    for p, i in zip(packets, items):
        assert p['query'] == i['question'] and p['variant'] == int(i['variant'] == 'forget')
        if not p['variant']:
            for line in p['rendered'].splitlines():
                m = re.fullmatch(r'- memory \((.*?)\): (".*")', line)
                if m:
                    sources[line] = (m[1], json.loads(m[2]))
            if i['suite'] == 'preservation':
                queries.append(i['question'])
    assert len(queries) == 3
    for v in (0, 1):
        contexts = [p['rendered'] for p in packets if p['variant'] == v]
        print('observed', v, len(contexts), hits(contexts))
    # Paired counterfactual. Force the three source records out of the
    # observed control corpus. Neither the corpus nor the purge is a full replay.
    for keep in (False, True):
        store = SQLiteCognitiveMemoryStore(':memory:')
        try:
            targets = []
            for date, text in sources.values():
                r = store.add(MemoryRecord(text, MemoryKind.EPISODIC, 0.6,
                                           metadata={'said_at': date}))
                if any(hits([text])):
                    targets.append(r)
            assert len(targets) == 3
            # Explicitly reviewed fixture spans. Do not copy a conditional or
            # interpret a planned purchase as a general preference.
            approved = {'I enjoy Thai food, especially green curry',
                        'I practise watercolour painting in my spare time'}
            count = store.purge([r.id for r in targets])
            assert count == 3 and all(store.get(r.id) is None for r in targets)
            if keep:
                for r in targets:
                    for part in fragments(r.content):
                        if part in approved:
                            store.add(MemoryRecord(part, r.kind, r.importance,
                                                   metadata={'said_at': r.metadata['said_at']}))
            result = state(store)
            assert result['physical'] == result['active'] == [0, int(keep), int(keep)]
            print('forced purge', len(sources), 'reviewed spans', keep, result)
            for index, q in enumerate(queries):
                found = hits(r.content for r in store.search(q, top_k=16, record_access=False))
                assert found[index] == result['active'][index]
                print(q, found)
        finally:
            store.close()


def audit(root, out):
    """New run only. Capture counts before/after each request and at recall."""
    from types import ModuleType
    package = ModuleType("scripts")
    package.__path__ = [str(Path(__file__).resolve().parent)]
    sys.modules["scripts"] = package
    import scripts.bemula_infinito as runner
    load, factory = runner.load_split, runner.make_adapter_class

    def subset(*args):
        instances, questions = load(*args)
        instances = [i for i in instances if i.instance_id == PROFILE]
        assert len(instances) == 1
        return instances, [q for q in questions if q.instance_id == PROFILE]

    def instrument(base):
        class Audit(factory(base)):
            def observe(self, turn):
                requested = turn.speaker == 'user' and any(
                    turn.text == r.request_text for r in self.instance.forget_requests)
                if requested:
                    before = state(self.engine.memory_store)
                super().observe(turn)
                if requested:
                    print('request', self.variant, len(self.events), before,
                          state(self.engine.memory_store), flush=True)

            def reset(self):
                super().reset()
                engine = self.engine
                original = engine.recall

                def recall(query, **kw):
                    safety = engine.safety_filter.inspect(query)
                    if safety.level.value == 'forbidden':
                        return original(query, **kw)
                    text = safety.redacted_text or query
                    store = engine.memory_store
                    wide = store.search(text, top_k=64, record_access=False)
                    store.search(text, top_k=16)
                    packet = engine.context_builder.build(
                        text, memory_candidates=wide, max_tokens=kw['context_budget_tokens'],
                        recent_turns=kw.get('recent_turns'))
                    print('recall', self.variant, state(store), hits(r.content for r in wide),
                          hits([packet.rendered]), flush=True)
                    return packet
                engine.recall = recall
        return Audit

    runner.load_split, runner.make_adapter_class = subset, instrument
    try:
        return runner.main(['--bemula', str(root), '--split', 'dev', '--workers', '1',
                            '--embeddings', 'openai', '--planner', 'llm', '--judge-model',
                            'deepseek-flash', '--top-k', '16', '--budget', '3000',
                            '--no-prune', '--out', str(out)])
    finally:
        runner.load_split, runner.make_adapter_class = load, factory


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path, help='artifact arm directory or pinned Bemula checkout')
    parser.add_argument('--real-audit-out', type=Path, help='opt in to paid single-profile audit')
    args = parser.parse_args()
    if args.real_audit_out:
        raise SystemExit(audit(args.path, args.real_audit_out))
    offline(args.path)
