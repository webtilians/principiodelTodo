"""B100 R9: generate one sealed batch with Bemula's own generators, never printing content.

Usage: python scripts/b100_r9_generate.py --bemula ../bemula --seed N --profiles K --start-index S --out DIR

Official scripts at the pinned commit, unchanged. Only the config differs from the default:
seed, scale.num_profiles, generation.gen_model and generation.sim_model. DeepSeek goes through
DEEPSEEK_API_KEY as in scripts/bemula_infinito.py. Prints counts, token usage and SHA-256 of
each file; the files themselves are not printed or read here.
"""
import argparse
import hashlib
import json
import os
import runpy
import sys
import threading
from pathlib import Path

GENERATOR = 'deepseek-v4-flash'
SEEDS = (30621470, 30691438, 10997018)
FILES = ('profiles.jsonl', 'dialogues.jsonl', 'questions.jsonl')

USAGE = {'calls': 0, 'prompt': 0, 'completion': 0}
LOCK = threading.Lock()


def make_config(base, seed, profiles, model=GENERATOR):
    cfg = json.loads(json.dumps(base))
    cfg['seed'] = int(seed)
    cfg.setdefault('scale', {})['num_profiles'] = int(profiles)
    gen = cfg.setdefault('generation', {})
    gen['gen_model'] = model
    gen['sim_model'] = model
    return cfg


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def count_lines(path):
    with open(path, 'rb') as f:
        return sum(1 for line in f if line.strip())


def patch(bemula):
    sys.path.insert(0, str(bemula))
    os.chdir(bemula)
    from bemula import llm

    def resolve_endpoint(model):
        if 'deepseek' in (model or '').lower():
            key = os.environ.get('DEEPSEEK_API_KEY')
            if not key:
                raise RuntimeError('DEEPSEEK_API_KEY is not set')
            return os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com'), key
        raise RuntimeError('R9 generation only uses ' + GENERATOR)

    llm.resolve_endpoint = resolve_endpoint
    original = llm.OpenAILLM.__init__

    def init(self, *a, **k):
        original(self, *a, **k)
        create = self._client.chat.completions.create

        def counted(*aa, **kk):
            resp = create(*aa, **kk)
            u = getattr(resp, 'usage', None)
            with LOCK:
                USAGE['calls'] += 1
                if u:
                    USAGE['prompt'] += u.prompt_tokens or 0
                    USAGE['completion'] += u.completion_tokens or 0
            return resp
        self._client.chat.completions.create = counted

    llm.OpenAILLM.__init__ = init


def run_module(name, argv):
    old = sys.argv
    sys.argv = [name] + argv
    try:
        runpy.run_module(name, run_name='__main__')
    finally:
        sys.argv = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bemula', required=True)
    ap.add_argument('--seed', type=int, required=True, choices=SEEDS)
    ap.add_argument('--profiles', type=int, required=True)
    ap.add_argument('--start-index', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bemula = Path(a.bemula).resolve()
    import yaml
    base = yaml.safe_load((bemula / 'configs' / 'default.yaml').read_text(encoding='utf-8'))
    cfg = out / 'config.yaml'
    cfg.write_text(yaml.safe_dump(make_config(base, a.seed, a.profiles)), encoding='utf-8')
    patch(bemula)
    p, d, q = (str(out / f) for f in FILES)
    run_module('scripts.generate_profiles', ['--config', str(cfg), '--limit', str(a.profiles),
                                             '--start-index', str(a.start_index), '--out', p])
    run_module('scripts.generate_dialogues', ['--config', str(cfg), '--profiles', p, '--out', d])
    run_module('scripts.generate_questions', ['--config', str(cfg), '--profiles', p,
                                              '--dialogues', d, '--out', q])
    report = {
        'seed': a.seed, 'generator': GENERATOR, 'start_index': a.start_index,
        'rows': {f: count_lines(out / f) for f in FILES},
        'sha256': {f: sha256(out / f) for f in FILES},
        'usage': dict(USAGE),
    }
    (out / 'seal.json').write_text(json.dumps(report, indent=1, sort_keys=True), encoding='utf-8')
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
