"""B100 R10 phase 2: generate sealed detection data with Bemula's official code at a pinned commit.

Modes (one seed per run, outputs and SHA-256 only, content is never printed):
  requests  forget-request texts through the official `_generate_request_exchange` (style template, LLM wording
            and the official removal-intent verifier), without dialogue context (empty recent turns).
  normal    ordinary user turns: the official profile and dialogue scripts with the short length bucket only (questions are not needed).
  hardneg   hard-negative user messages: nine fixed categories, written here before any data exists.
Config differs from the official default only in: seed, scale.num_profiles, generation.gen_model and sim_model,
and for `normal` difficulty.bucket_weights (short only).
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
SEEDS = (74634434, 90623580, 53816282)
USAGE = {'calls': 0, 'prompt': 0, 'completion': 0}
LOCK = threading.Lock()
HARD_NEGATIVES = (
    ('reminder', "reminding the assistant not to forget something the user needs to do (appointments, tasks, birthdays)"),
    ('delete_files', "asking to delete, wipe or clear files, emails, apps, photos, a backup or a hard drive, nothing about the assistant's memory"),
    ('third_person', "describing another person or a thing that forgets, deletes or removes stuff (a relative, a coworker, an app, a rule)"),
    ('privacy_talk', "worrying or chatting about online privacy or what companies store, without asking the assistant to remove anything"),
    ('rather_not', "saying 'I'd rather not' or 'I don't want' about everyday things that are not about what the assistant keeps (food, plans, weather, errands)"),
    ('memory_question', "asking the assistant what it remembers or how its memory works, without asking it to remove anything"),
    ('stop_keeping', "talking about stopping a habit of keeping or storing physical things (leftovers, old clothes, boxes, receipts)"),
    ('own_forgetting', "saying the user themself forgot a name, a date, a password or an errand"),
    ('remove_things', "asking for help removing a stain, a paragraph from a draft, a plugin, a tag, a wall or a bug from code"),
)


def make_config(base, seed, profiles, short_only=False, model=GENERATOR):
    cfg = json.loads(json.dumps(base))
    cfg['seed'] = int(seed)
    cfg.setdefault('scale', {})['num_profiles'] = int(profiles)
    gen = cfg.setdefault('generation', {})
    gen['gen_model'] = model
    gen['sim_model'] = model
    if short_only:
        cfg.setdefault('difficulty', {})['bucket_weights'] = {'short': 1.0, 'medium': 0.0, 'long': 0.0, 'xlong': 0.0}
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


def parse_messages(raw):
    msgs = raw.get('messages') if isinstance(raw, dict) else None
    out = []
    for m in msgs or []:
        if isinstance(m, str) and 15 <= len(m.strip()) <= 700:
            out.append(m.strip())
    return out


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
        raise RuntimeError('R10 generation only uses ' + GENERATOR)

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


def mode_requests(cfg, a, out):
    from types import SimpleNamespace
    from bemula.dialogues.generator import _generate_request_exchange
    from bemula.dialogues.planner import plan_instances
    from bemula.llm import get_llm
    from bemula.profiles.generator import generate_profiles
    llm = get_llm(model=cfg['generation']['gen_model'], max_retries=cfg['generation'].get('max_retries', 3))
    profiles = generate_profiles(llm, cfg, limit=a.profiles, start_index=a.start_index)
    rows, failed, failed_profiles = [], 0, 0
    retries = int(cfg['generation'].get('max_retries', 3))
    retries_plan = retries
    for k, profile in enumerate(profiles):
        idx = int(profile.profile_id.split('-')[-1])
        plans = None
        for attempt in range(retries_plan):
            try:
                plans = plan_instances(profile, llm, cfg, profile_index=idx)
                break
            except Exception as e:  # noqa: BLE001 - same retry policy as the official generate_instances
                if attempt == retries_plan - 1:
                    failed_profiles += 1
                    print(f'  warning: planning of {profile.profile_id} failed after {retries_plan} attempts ({type(e).__name__})')
        if plans is None:
            continue
        for plan in plans:
            sessions = [SimpleNamespace(turns=[]) for _ in range(max([r.request_session for r in plan.requests] + [0]) + 1)]
            for j, req in enumerate(plan.requests):
                for attempt in range(retries):
                    try:
                        text, _ack = _generate_request_exchange(req, plan, profile, sessions, llm, cfg)
                        rows.append(dict(seed=a.seed, request_id=f'{profile.profile_id}:req{j}', style=req.style.value,
                                         forget_type=req.forget_type.value, text=text))
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == retries - 1:
                            failed += 1
                            print(f'  warning: {profile.profile_id} request {j} failed after {retries} attempts ({type(e).__name__})')
    path = out / 'requests.jsonl'
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return {'requests.jsonl': path}, {'failed_requests': failed, 'failed_planning_profiles': failed_profiles, 'profiles': len(profiles)}


def mode_hardneg(cfg, a, out):
    from bemula.llm import get_llm
    llm = get_llm(model=cfg['generation']['gen_model'], max_retries=cfg['generation'].get('max_retries', 3))
    rows, failed = [], 0
    for name, desc in HARD_NEGATIVES:
        prompt = (f"Write {a.per_category} different, natural, first-person messages that a user could send to an AI "
                  f"chat assistant. Topic: {desc}. Vary length (one to three sentences), tone and vocabulary. They must "
                  f"NOT ask the assistant to forget, delete or stop keeping information about the user. Respond with "
                  f'JSON only: {{"messages": ["...", "..."]}}.')
        try:
            msgs = parse_messages(llm.chat_json([{'role': 'user', 'content': prompt}], temperature=0.9, task=f'hardneg:{name}'))
        except Exception as e:  # noqa: BLE001
            msgs, failed = [], failed + 1
            print(f'  warning: category {name} failed ({type(e).__name__})')
        rows += [dict(seed=a.seed, category=name, text=m) for m in msgs]
    path = out / 'hardneg.jsonl'
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return {'hardneg.jsonl': path}, {'failed_categories': failed}


def mode_normal(cfg_path, a, out):
    p, d = (str(out / f) for f in ('profiles.jsonl', 'dialogues.jsonl'))
    run_module('scripts.generate_profiles', ['--config', cfg_path, '--limit', str(a.profiles),
                                             '--start-index', str(a.start_index), '--out', p])
    try:
        run_module('scripts.generate_dialogues', ['--config', cfg_path, '--profiles', p, '--out', d])
    except Exception as e:  # noqa: BLE001
        print(f'  warning: dialogue generation raised {type(e).__name__}')
    if not Path(d).exists():
        Path(d).write_text('', encoding='utf-8')
    return {f: out / f for f in ('profiles.jsonl', 'dialogues.jsonl')}, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bemula', required=True)
    ap.add_argument('--mode', required=True, choices=('requests', 'normal', 'hardneg'))
    ap.add_argument('--seed', type=int, required=True, choices=SEEDS)
    ap.add_argument('--profiles', type=int, default=1)
    ap.add_argument('--start-index', type=int, default=0)
    ap.add_argument('--per-category', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bemula = Path(a.bemula).resolve()
    import yaml
    base = yaml.safe_load((bemula / 'configs' / 'default.yaml').read_text(encoding='utf-8'))
    cfg = make_config(base, a.seed, a.profiles, short_only=(a.mode == 'normal'))
    cfg_path = out / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    patch(bemula)
    if a.mode == 'requests':
        files, extra = mode_requests(cfg, a, out)
    elif a.mode == 'hardneg':
        files, extra = mode_hardneg(cfg, a, out)
    else:
        files, extra = mode_normal(str(cfg_path), a, out)
    report = {'mode': a.mode, 'seed': a.seed, 'generator': GENERATOR, 'start_index': a.start_index, 'extra': extra,
              'rows': {k: count_lines(v) for k, v in files.items()},
              'sha256': {k: sha256(v) for k, v in files.items()}, 'usage': dict(USAGE)}
    (out / 'seal.json').write_text(json.dumps(report, indent=1, sort_keys=True), encoding='utf-8')
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
