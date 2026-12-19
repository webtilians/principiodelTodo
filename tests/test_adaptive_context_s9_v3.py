"""S9 of #365: project and kind completed in the selection (CT), with the observatory's trial, held-out scorer and audit.

The functional checks of docs/ADAPTIVE_CONTEXT_S9_PROTOCOL.md. S7's and S8's checks (test_adaptive_context_v3.py,
test_adaptive_context_s7_v3.py and test_adaptive_context_s8_v3.py) must pass unchanged beside these.
"""
import importlib.util
import json
import random
import re
import subprocess
import sys
import uuid
from datetime import date, timedelta
from pathlib import Path

import pytest

from src.infinito3 import adaptive_context
from src.infinito3.adaptive_context import EMPTY, select
from src.infinito3.mcp_server import KINDS, _is_about
from tests.test_adaptive_context_v3 import Ranker, count, fill, memory, tables

ROOT = Path(__file__).resolve().parents[1]
S8_COMMIT = "ec5bbdc"  # master with S8 (#394) merged: S8's selection, before S9's code
QUERY = "¿Qué hago ahora?"


def note(m, text, kind, project, day):
    answer = m.remember(text, kind=kind, project=project, date=(date(2026, 1, 1) + timedelta(days=day)).isoformat())
    assert answer.startswith("Remembered"), answer
    return answer.split()[2].rstrip(".")


class Placed(Ranker):
    """The test ranker, with hand-placed vectors for texts that carry a key in brackets, such as [P1]."""

    def __init__(self, folder, placed, size=8):
        super().__init__(folder, size)
        self.placed = placed

    def vector(self, text, cache=None):
        import numpy as np

        key = re.search(r"\[(\w+)\]", text)
        if key is None or key.group(1) not in self.placed:
            return super().vector(text, cache)
        self.calls += 1
        v = np.zeros(self.size, dtype=np.float32)
        for axis, value in self.placed[key.group(1)].items():
            v[axis] = value
        return v / np.linalg.norm(v)


def complete(m, ranker, query=QUERY, **opts):
    return select(m.store, ranker, query, count=count, view="status", ids="short", tags="complete", **opts)


def c8(m, ranker, query=QUERY, **opts):
    return select(m.store, ranker, query, count=count, view="status", ids="short", **opts)


def same(a, b):
    return ((a.rendered, a.ids, a.tokens, a.status, a.projects, a.resolved_by, a.aliases)
            == (b.rendered, b.ids, b.tokens, b.status, b.projects, b.resolved_by, b.aliases))


def random_account(m, rng, names, complete_only=False):
    """Up to 40 memories with random projects, kinds and dates; with complete_only, each has a project and a kind,
    or has neither and names no project."""
    kinds = list(KINDS) + ["status", None]
    for k in range(rng.randint(5, 40)):
        project, kind = rng.choice(names + [None]), rng.choice(kinds)
        if complete_only and (project is None or kind is None):
            note(m, f"Me gustan las respuestas cortas, número {k}.", None, None, 0)
            continue
        text = f"Día {k}, proyecto {project or 'ninguno'}. Nota {rng.randint(0, 10 ** 6)} {rng.choice(names)}."
        note(m, text, kind, project, rng.randint(1, 99))


# 1. tags="given" is S8's.

def s8_select(folder, monkeypatch):
    """S8's adaptive_context, as merged into master, loaded beside this one; None without the git history."""
    try:
        source = subprocess.run(["git", "show", f"{S8_COMMIT}:src/infinito3/adaptive_context.py"], cwd=ROOT,
                                capture_output=True, text=True, encoding="utf8", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if source.returncode != 0 or "def select" not in source.stdout:
        return None
    path = folder / "s8_adaptive_context.py"
    path.write_text(source.stdout, encoding="utf8")
    name = "src.infinito3._s8_adaptive_context"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module.select


def test_tags_given_is_s8s_select_for_every_view_and_id_form(tmp_path, monkeypatch):
    old = s8_select(tmp_path, monkeypatch)
    names = ["Ámbar", "Berilo", "Cuarzo", "Diorita"]
    for seed in range(5):
        rng = random.Random(f"S9-given-{seed}")
        m, ranker = memory(tmp_path / str(seed), monkeypatch)
        random_account(m, rng, names)
        for query in (QUERY, "Seguimos", "¿Qué falta en Berilo?", "cuarzo y ámbar"):
            for view in ("overview", "status"):
                for ids in ("full", "short"):
                    for budget in (60, 2000):
                        given = select(m.store, ranker, query, count=count, view=view, ids=ids, budget=budget,
                                       tags="given")
                        default = select(m.store, ranker, query, count=count, view=view, ids=ids, budget=budget)
                        assert same(given, default) and given.completed == {} and "tags_ms" not in given.split
                        if old is not None:
                            s8 = old(m.store, ranker, query, count=count, view=view, ids=ids, budget=budget)
                            assert same(given, s8)
        m.close()
    if old is None:
        pytest.skip("S8's selection is not in this checkout's history: only the defaults were compared")


def test_tags_complete_needs_the_status_view(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    with pytest.raises(ValueError):
        select(m.store, ranker, QUERY, count=count, tags="complete")
    with pytest.raises(ValueError):
        select(m.store, ranker, QUERY, count=count, view="overview", tags="complete")
    with pytest.raises(ValueError):
        select(m.store, ranker, QUERY, count=count, view="status", tags="inferred")
    m.close()


# 2. Project.

def test_an_untagged_memory_takes_the_one_known_project_its_words_name(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    ids = {}
    ids["a"] = note(m, "Día 2, proyecto Ámbar. Fase de diseño.", "status", "Ámbar", 2)
    ids["b"] = note(m, "Día 3, proyecto Berilo. Fase de pruebas.", "status", "Berilo", 3)
    ids["one"] = note(m, "Hay que llamar al cliente de ámbar mañana.", "pending", None, 9)
    ids["two"] = note(m, "Ámbar y Berilo comparten proveedor.", "pending", None, 8)
    ids["none"] = note(m, "Hay que comprar café.", "pending", None, 7)
    ids["unknown"] = note(m, "Cuarzo arranca en marzo.", "pending", None, 6)
    ids["part"] = note(m, "Los ámbares llegaron rotos, hay que devolverlos.", "pending", None, 5)
    ids["given"] = note(m, "Día 4, proyecto Berilo. Falta: avisar a Ámbar.", "pending", "Berilo", 4)
    found = complete(m, ranker)
    assert found.completed == {ids["one"]: {"project": "Ámbar"}}
    assert found.status == (ids["a"], ids["one"], ids["b"], ids["given"])  # Ámbar's block, newest, then Berilo's
    before = c8(m, ranker)
    assert ids["one"] not in before.status and before.completed == {}
    m.close()


def test_a_project_named_in_another_case_is_shown_as_tagged(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    note(m, "Día 2, proyecto Ámbar. Fase de diseño.", "status", "Ámbar", 2)
    one = note(m, "ÁMBAR: hay que cerrar el presupuesto.", "pending", None, 3)
    assert complete(m, ranker).completed == {one: {"project": "Ámbar"}}
    m.close()


# 3. Kind.

KINDED = {  # cosine to B, to A: B's five nearest given kinds are 3 facts; A's are 3 pending
    "P1": ("pending", {0: 1, 3: 0.3}), "P2": ("pending", {0: 1, 2: 0.3}), "P3": ("pending", {0: 1, 1: 1}),
    "F1": ("fact", {0: 1, 2: 0.5}), "F2": ("fact", {0: 1, 2: 0.6}), "F3": ("fact", {0: 1, 2: 0.7}),
    "F4": ("fact", {3: 1}),
}


def test_a_kind_comes_from_three_of_the_five_nearest_given_kinds_and_a_completed_one_never_votes(tmp_path,
                                                                                                 monkeypatch):
    placed = {key: vec for key, (_, vec) in KINDED.items()}
    placed.update(A={0: 1, 1: 0.4}, B={0: 1}, Y={0: 1, 1: 0.1})
    ranker = Placed(tmp_path / "ranker", placed)
    m, _ = memory(tmp_path, monkeypatch, ranker=ranker)
    ids = {key: note(m, f"Día {k}, proyecto Berilo. Nota [{key}].", kind, "Berilo", k)
           for k, (key, (kind, _)) in enumerate(KINDED.items(), 1)}
    ids["A"] = note(m, "Día 20, proyecto Jade. Nota [A].", None, "Jade", 20)
    ids["B"] = note(m, "Día 21, proyecto Jade. Nota [B].", None, "Jade", 21)
    ids["Y"] = note(m, "Una nota suelta [Y].", None, None, 22)  # no project: no kind
    found = complete(m, ranker)
    # A's nearest: P3, P1, P2, F1, F2. B's: P1, P2, F1, F2, F3; A (pending) would be third if completed kinds voted.
    assert found.completed == {ids["A"]: {"kind": "pending"}, ids["B"]: {"kind": "fact"}}
    assert ids["A"] in found.status and ids["B"] not in found.status
    for key in KINDED:  # a given kind is never changed
        assert ids[key] not in found.completed
    m.close()


@pytest.mark.parametrize("kinds, expected", [
    (["pending", "pending", "fact", "fact", "decision"], None),           # no kind has 3 of 5
    (["pending", "pending", "pending", "fact"], "pending"),               # fewer than 5: all of them vote
    (["pending", "pending"], None),                                       # 2 votes are not enough
    (["status", "status", "status", "fact", "fact", "pending"], "status"),  # any given kind can win
])
def test_three_votes_are_needed_and_with_fewer_than_five_all_vote(tmp_path, monkeypatch, kinds, expected):
    placed = {f"K{k}": {0: 1, 1 + k: 0.1 * (k + 1)} for k in range(len(kinds))}
    placed["X"] = {0: 1}
    ranker = Placed(tmp_path / "ranker", placed, size=12)
    m, _ = memory(tmp_path, monkeypatch, ranker=ranker)
    for k, kind in enumerate(kinds):
        note(m, f"Día {k + 1}, proyecto Berilo. Nota [K{k}].", kind, "Berilo", k + 1)
    x = note(m, "Día 30, proyecto Jade. Nota [X].", None, "Jade", 30)
    found = complete(m, ranker)
    assert found.completed == ({x: {"kind": expected}} if expected else {})
    m.close()


@pytest.mark.parametrize("ascending", [True, False])
def test_equal_cosines_are_broken_by_id(tmp_path, monkeypatch, ascending):
    counter = iter(range(1, 10 ** 6))
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=(next(counter) if ascending
                                                               else 10 ** 30 - next(counter))))
    placed = {"K1": {0: 1, 1: 0.2}, "K2": {0: 1, 1: 0.2}, "K3": {0: 1, 1: 0.5}, "K4": {0: 1, 1: 0.5},
              "Ta": {0: 1, 1: 0.8}, "Tb": {0: 1, 1: 0.8}, "X": {0: 1}}
    ranker = Placed(tmp_path / "ranker", placed)
    m, _ = memory(tmp_path, monkeypatch, ranker=ranker)
    for k, (key, kind) in enumerate([("K1", "pending"), ("K2", "pending"), ("K3", "fact"), ("K4", "fact"),
                                     ("Ta", "pending"), ("Tb", "fact")], 1):
        note(m, f"Día {k}, proyecto Berilo. Nota [{key}].", kind, "Berilo", k)
    x = note(m, "Día 30, proyecto Jade. Nota [X].", None, "Jade", 30)
    # Ta and Tb tie as fifth nearest: the lower id, Ta when ids ascend with writing, votes.
    expected = "pending" if ascending else "fact"
    for _ in range(3):
        assert complete(m, ranker).completed == {x: {"kind": expected}}
        assert complete(m, ranker, use_cache=False).completed == {x: {"kind": expected}}
    m.close()


def test_a_memory_completed_for_both_fields_and_the_resume_rule_reads_completed_tags(tmp_path, monkeypatch):
    placed = {"P1": {0: 1, 1: 0.1}, "P2": {0: 1, 1: 0.2}, "P3": {0: 1, 1: 0.3}, "S": {0: 1}}
    ranker = Placed(tmp_path / "ranker", placed)
    m, _ = memory(tmp_path, monkeypatch, ranker=ranker)
    note(m, "Día 1, proyecto Ámbar. Hito [P1].", "status", "Ámbar", 1)
    note(m, "Día 2, proyecto Ámbar. Hito [P2].", "status", "Ámbar", 2)
    note(m, "Día 3, proyecto Ámbar. Hito [P3].", "status", "Ámbar", 3)
    note(m, "Día 5, proyecto Berilo. Fase de cierre.", "status", "Berilo", 5)
    s = note(m, "Ámbar entra en pruebas [S].", None, None, 9)
    found = complete(m, ranker, "Seguimos")
    assert found.completed == {s: {"project": "Ámbar", "kind": "status"}}
    assert found.projects == ("Ámbar",) and found.resolved_by == "resume"
    assert c8(m, ranker, "Seguimos").projects == ("Berilo",)
    m.close()


def test_resume_falls_back_to_the_newest_memory_with_a_given_or_completed_project(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    note(m, "Día 1, proyecto Ámbar. Llegó el pedido.", "fact", "Ámbar", 1)
    note(m, "Día 3, proyecto Berilo. Llegó la factura.", "decision", "Berilo", 3)
    note(m, "Ámbar ya tiene la madera.", "fact", None, 9)
    assert complete(m, ranker, "Seguimos").projects == ("Ámbar",)
    assert c8(m, ranker, "Seguimos").projects == ("Berilo",)
    m.close()


# 4. Equality.

def test_ct_equals_c8_when_nothing_needs_completing(tmp_path, monkeypatch):
    names = ["Ámbar", "Berilo", "Cuarzo", "Diorita", "Jade"]
    for seed in range(6):
        rng = random.Random(f"S9-nothing-{seed}")
        m, ranker = memory(tmp_path / str(seed), monkeypatch)
        random_account(m, rng, names, complete_only=True)
        for query in (QUERY, "Seguimos", "¿Qué me falta en Jade?", "cuarzo"):
            for budget in (60, 200, 2000):
                a, b = complete(m, ranker, query, budget=budget), c8(m, ranker, query, budget=budget)
                assert same(a, b) and a.completed == {}
        m.close()


def test_ct_equals_c8_whenever_the_query_names_a_tagged_project(tmp_path, monkeypatch):
    names = ["Ámbar", "Berilo", "Cuarzo", "Diorita", "Jade"]
    for seed in range(6):
        rng = random.Random(f"S9-named-{seed}")
        m, ranker = memory(tmp_path / str(seed), monkeypatch)
        random_account(m, rng, names)
        tagged = sorted({r.metadata.get("project") for r in m.store.all() if r.metadata.get("project")})
        for name in tagged:
            for query in (f"¿Qué me falta en {name}?", f"Seguimos con {name}", f"{name.casefold()} y Berilo"):
                for budget in (60, 200, 2000):
                    a, b = complete(m, ranker, query, budget=budget), c8(m, ranker, query, budget=budget)
                    assert a.resolved_by == b.resolved_by == "name"
                    assert same(a, b) and a.completed == {}
        m.close()


# 5. Reads only.

def test_ct_reads_only(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    random_account(m, random.Random("S9-reads"), ["Ámbar", "Berilo", "Cuarzo"])
    note(m, "Ámbar: falta revisar el contrato.", None, None, 50)

    def state():
        memories = m.store._conn.execute("SELECT * FROM memories ORDER BY id").fetchall()
        cache = m.store._conn.execute("SELECT * FROM meaning_cache ORDER BY memory_id").fetchall()
        return tables(m.store), memories, cache, [(r.id, dict(r.metadata)) for r in m.store.all()]

    before = state()
    for query in (QUERY, "Seguimos", "Ámbar"):
        complete(m, ranker, query)
        complete(m, ranker, query, use_cache=False)
    assert state() == before
    m.close()


# 6. Filters.

def test_each_filter_holds_for_ct(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    note(m, "Día 13, proyecto Basalto. Fase de cierre.", "status", "Basalto", 13)
    stored = {r.id: r for r in m.store.all()}
    whole = complete(m, ranker)
    assert len(whole.ids) == len(stored)
    by_project = complete(m, ranker, project="basalto")
    assert len(by_project.ids) == sum(_is_about(r, "basalto") for r in stored.values()) == 5
    assert all(_is_about(stored[i], "basalto") for i in by_project.ids)
    by_kind = complete(m, ranker, kind="status")
    assert [stored[i].metadata["kind"] for i in by_kind.ids] == ["status"] and by_kind.completed == {}
    assert len(complete(m, ranker, limit=2).ids) == 2
    short = complete(m, ranker, max_chars=200)
    assert len(short.rendered) <= 200 and short.ids
    together = complete(m, ranker, project="Basalto", kind="pending", limit=1, max_chars=150)
    (one,) = together.ids
    assert len(together.rendered) <= 150 and _is_about(stored[one], "Basalto")
    assert stored[one].metadata["kind"] == "pending"
    assert complete(m, ranker, project="Nadie").rendered == EMPTY
    m.close()


def test_with_the_project_filter_only_that_project_is_known(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    note(m, "Día 2, proyecto Ámbar. Fase de diseño.", "status", "Ámbar", 2)
    note(m, "Día 3, proyecto Berilo. Fase de pruebas.", "status", "Berilo", 3)
    both = note(m, "Ámbar y Berilo: falta la firma.", "pending", None, 9)
    # Without the filter it names two known projects; with it, only Ámbar is known.
    assert complete(m, ranker).completed == {}
    assert complete(m, ranker, project="Ámbar").completed == {both: {"project": "Ámbar"}}
    m.close()


# 7. Standard library.

def test_it_imports_without_numpy():
    code = """
import sys
sys.modules["numpy"] = None
from src.infinito3 import adaptive_context
assert adaptive_context.TAG_FORMS == ("given", "complete") and adaptive_context.NEIGHBOURS == 5
assert adaptive_context.VOTES == 3
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


def test_the_split_names_the_completion(tmp_path, monkeypatch):
    m, ranker = memory(tmp_path, monkeypatch)
    fill(m)
    split = complete(m, ranker).split
    assert set(split) == {"read_ms", "model_ms", "rest_ms", "tags_ms"} and split["tags_ms"] >= 0
    assert set(c8(m, ranker).split) == {"read_ms", "model_ms", "rest_ms"}
    m.close()


def test_the_module_still_says_it_reads_only():
    assert "Nothing is stored" in adaptive_context.__doc__ and "S9" in adaptive_context.__doc__


# 8. Part A: the brief, the format check, the writing path and the scorer.

def test_the_brief_is_the_protocols_appendix_verbatim():
    from observatory.s9_heldout import BRIEF, PERSONAS, brief

    text = (ROOT / "docs" / "ADAPTIVE_CONTEXT_S9_PROTOCOL.md").read_text(encoding="utf8")
    appendix = text.split("## Appendix: the held-out writer's brief", 1)[1]
    quoted = [line[1:].strip() for line in appendix.splitlines() if line.startswith(">")]
    paragraphs, current = [], []
    for line in quoted:
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    paragraphs.append(" ".join(current))
    assert BRIEF == "\n\n".join(paragraphs)
    listed = re.findall(r"^\d+\. (.+)$", appendix, re.M)
    assert tuple(listed) == PERSONAS and len(PERSONAS) == 16
    assert brief(16).endswith("The person: " + PERSONAS[15]) and "PERSONA" not in brief(1)


def test_the_format_check_drops_and_counts():
    from observatory.s9_heldout import check_format, needs_rewrite

    good = dict(statement="Ámbar pasa a pruebas.", kind="status", source=None, project="Ámbar", date="2026-03-02")
    lines = [json.dumps(good, ensure_ascii=False),
             json.dumps(dict(good, kind=None, date="2026-04-26")),       # null kind: a note with no kind
             "",                                                          # blank: not a note
             "```json",                                                   # not JSON
             json.dumps(dict(good, extra=1)),                             # another field
             json.dumps({k: v for k, v in good.items() if k != "source"}),  # a field missing
             json.dumps(dict(good, statement=" ")),
             json.dumps(dict(good, kind="tarea")),
             json.dumps(dict(good, date="2026-03-01")),                   # before the eight weeks
             json.dumps(dict(good, date="2026-04-27")),                   # after
             json.dumps(dict(good, date="20260310")),
             json.dumps(dict(good, date=None)),
             json.dumps(dict(good, project=3)),
             "[1, 2]"]
    valid, dropped, blank = check_format("\n".join(lines))
    assert [v["line"] for v in valid] == [1, 2] and valid[1]["kind"] is None
    assert dropped == {"json": 6, "kind": 1, "date": 4} and blank == 1
    assert needs_rewrite(valid) and not needs_rewrite(valid * 30)


def test_heldout_draws_points_and_calls():
    from observatory.s9_heldout import call, draws, points

    assert draws("x", 5) == draws("x", 5) and draws("x", 5) != draws("y", 5) and len(draws("x", 7)) == 7
    rng = random.Random("S9-heldout:x")
    assert draws("x", 1) == [[rng.random() < 0.5, rng.random() < 0.5]]
    assert points(45) == [20, 40, 45] and points(40) == [20, 40] and points(7) == [7] and points(0) == []
    note_ = dict(statement="s", kind="pending", source="", project="Jade", date="2026-03-05", line=4)
    assert call(note_) == dict(statement="s", kind="pending", source=None, project="Jade", date="2026-03-05")
    assert call(note_, [True, False])["project"] is None and call(note_, [True, False])["kind"] == "pending"
    assert call(note_, [False, True]) == dict(call(note_), kind=None)


def heldout_notes():
    rows = [("Proyecto Ámbar: fase de diseño.", "status", "Ámbar"),
            ("Falta enviar el presupuesto de Ámbar.", "pending", "Ámbar"),
            ("Berilo está en pruebas.", "status", "Berilo"),
            ("Hay que revisar la factura de Berilo.", "to_verify", "Berilo"),
            ("Falta enviar el presupuesto de Ámbar.", "pending", "Ámbar"),  # the same words: merged
            ("¿Qué hora es?", "fact", None),                               # a question: refused
            ("Ámbar entra en pruebas.", "status", "Ámbar")]
    return [dict(statement=s, kind=k, source=None, project=p, date=f"2026-03-{n + 2:02d}", line=n + 1)
            for n, (s, k, p) in enumerate(rows)]


def test_heldout_accounts_on_the_real_path(tmp_path, monkeypatch):
    from observatory.s9_heldout import write_account

    pytest.importorskip("numpy")
    monkeypatch.setenv("INFINITO_ADAPTIVE_CONTEXT", "on")
    ranker = Ranker(tmp_path / "ranker")
    notes = heldout_notes()
    truth = write_account(notes, ranker, count)
    assert [e[1] for e in truth["log"]] == ["write"] * 4 + ["merged", "refused", "write"]
    (snap,) = truth["snapshots"]
    assert snap["at"] == 7 and "error" not in snap
    assert snap["truth"]["blocks"] == [["ámbar", 7, [2]], ["berilo", 3, [4]]]
    assert snap["holdings"]["5"] == ["ámbar", "pending"] and "6" not in snap["holdings"]
    w50 = write_account(notes, ranker, count, [[True, True]] * 7)  # every tag dropped: C8 sees nothing
    (snap,) = w50["snapshots"]
    assert snap["C8"]["blocks"] == [] and snap["CT"]["blocks"] == [] and snap["CT"]["completed"] == {}
    half = write_account(notes, ranker, count, [[True, False], [False, True]] * 3 + [[True, False]])
    (snap,) = half["snapshots"]
    # Line 1 kept its kind and names Ámbar, which line 2 is tagged with: CT gives it back its project.
    assert snap["CT"]["completed"].get("1") == {"project": "Ámbar"}
    assert all(b[0] in ("ámbar", "berilo") for b in snap["CT"]["blocks"])


def test_the_part_a_scorer_on_a_hand_made_snapshot():
    from observatory.s9_heldout import score_snapshot

    notes = {1: ("Ámbar", "status"), 2: ("Ámbar", "pending"), 3: ("Berilo", "status"), 4: ("Berilo", "to_verify"),
             5: (None, "pending"), 6: ("Ámbar", "fact")}
    notes = {k: dict(statement="", project=p, kind=kd) for k, (p, kd) in notes.items()}
    holding = {"1": ["ámbar", "status"], "2": ["ámbar", "pending"], "3": ["berilo", "status"],
               "4": ["berilo", "to_verify"], "5": ["", "pending"], "6": ["ámbar", "fact"]}
    truth = dict(blocks=[["ámbar", 1, [2]], ["berilo", 3, [4]]], completed={}, kindless=[])
    c8 = dict(blocks=[["berilo", 3, []]], completed={}, kindless=[4, 6])
    ct = dict(blocks=[["ámbar", 1, [5, 2]], ["berilo", None, [4, 6]]], kindless=[4, 6],
              completed={"5": {"project": "Ámbar"}, "6": {"project": "Berilo", "kind": "pending"},
                         "4": {"kind": "to_verify"}})
    c = score_snapshot(truth, holding, c8, ct, notes)
    expected = dict(status_targets=2, open_targets=2, status_right_C8=1, open_right_C8=0, status_right_CT=1,
                    open_right_CT=2, records_CT=5, false_CT=2, stale_CT=0, records_C8=1, false_C8=0,
                    open_shown_CT=4, open_true_CT=2, open_truth_CT=2, open_found_CT=2, open_shown_C8=0,
                    open_truth_C8=2, open_found_C8=0, first_same_C8=0, first_same_CT=1, snapshots=1,
                    projects_completed=2, projects_right=0, open_kindless=1, open_completed=2,
                    open_completed_right=1, status_kindless=0, status_completed=0)
    assert {k: c.get(k, 0) for k in expected} == expected
    assert c["kind:fact->pending"] == 1 and c["kind:to_verify->to_verify"] == 1
    # An older true status is stale, not false.
    old = dict(ct, blocks=[["ámbar", 6, []]], completed={"6": {"kind": "status"}})
    held = dict(holding, **{"6": ["ámbar", "status"]})
    c = score_snapshot(truth, held, c8, old, notes)
    assert (c["records_CT"], c["false_CT"], c["stale_CT"]) == (1, 0, 1)


@pytest.mark.parametrize("ct_status, false, right, passed", [
    (63, 10, 95, True), (62, 10, 95, False), (63, 11, 95, False), (63, 10, 94, False)])
def test_gate_8_bars(ct_status, false, right, passed):
    from observatory.s9_heldout import gate

    pooled = dict(status_targets=100, status_right_C8=25, status_right_CT=ct_status, open_targets=50,
                  open_right_C8=10, open_right_CT=40, records_CT=100, false_CT=false, records_C8=30,
                  projects_completed=100, projects_right=right)
    verdict = gate(pooled, dict(unlogged=0, view_errors=0))
    assert verdict["passed"] is passed and verdict["recovery_open"]["passed"]
    assert not gate(pooled, dict(unlogged=0, view_errors=1))["passed"]


def test_name_shares_use_whole_words():
    from observatory.s9_heldout import name_shares

    notes = [dict(statement="Ámbar va bien", project="Ámbar"), dict(statement="Los ámbares", project="Ámbar"),
             dict(statement="Ámbar y Berilo", project=None), dict(statement="nada", project="Berilo")]
    assert name_shares(notes) == dict(notes=4, tagged=3, name_own=1, name_many=1, projects=2)


# The trial's checks and the audit's completion counts.

def test_the_s9_writer_draws_from_its_own_prefix():
    from observatory import s8_writer, s9_trial
    from observatory.s5_histories import generate

    _, h, _ = generate("writer-S9", "resume", "direct", "plain")
    a, b = s9_trial.draws("x", h), s8_writer.draws("x", h)
    assert set(a) == set(b) and a != b
    rng = random.Random("S9-writer:x")
    first = next(iter(a))
    assert a[first] == [rng.random() < 0.5, rng.random() < 0.5]


def test_ct_differs_completions_and_written_tags():
    from observatory.s5_histories import IDENTITY, generate
    from observatory.s9_trial import bad_completions, ct_differs, written_tags

    base = dict(text="t", ids=["a"], tokens=3, resolved_by="")
    runs = {("w", "c", "C8"): base, ("w", "c", "CT"): dict(base, text="x"),          # W100: must equal
            ("u", "c", "C8"): base, ("u", "c", "CT"): dict(base, text="x"),          # W50, unnamed: may differ
            ("n", "c", "C8"): dict(base, resolved_by="name"),
            ("n", "c", "CT"): dict(base, resolved_by="name", tokens=4),              # named: must equal
            ("e", "c", "C8"): base, ("e", "c", "CT"): dict(error="boom")}
    writers = {"w": dict(writer="W100"), "u": dict(writer="W50"), "n": dict(writer="W50"), "e": dict(writer="W50")}
    assert ct_differs(runs, [("w", "c"), ("u", "c"), ("n", "c"), ("e", "c")], writers) == [
        ("w", "c"), ("n", "c"), ("e", "c")]
    job = dict(account=dict(log=[["g1", "write", "m1", 0, 1.0, 0.1], ["g2", "write", "m2", 0, 1.0, 0.1],
                                 ["g3", "write", "m1", 1, 1.0, None]]))
    w50 = dict(writer="W50", drops={"g1": [True, False], "g2": [False, True], "g3": [False, False]})
    assert bad_completions(dict(completed={"m1": {"project": "P"}, "m2": {"kind": "fact"}}), job, w50) == 0
    assert bad_completions(dict(completed={"m1": {"kind": "fact"}}), job, w50) == 1
    assert bad_completions(dict(completed={"m9": {"kind": "fact"}}), job, w50) == 1
    assert bad_completions(dict(completed={"m1": {"project": "P"}}), job, dict(writer="W100", drops={})) == 1
    _, h, _ = generate("tags-S9", "resume", "direct", "plain")
    tags = written_tags(h)
    from observatory.s7_writer import pools

    for r in pools(h):
        if r["id"] in tags and r["text"] == IDENTITY:
            assert tags[r["id"]] == (None, None)
    assert "status" in {k for _, k in tags.values()} and all(p for p, k in tags.values() if k)


def test_the_audit_counts_completed_values_against_the_writer():
    from observatory.s9_audit import completion

    job = dict(account=dict(log=[["g1", "write", "m1", 0, 1.0, 0.1], ["g2", "write", "m2", 0, 1.0, 0.1]]))
    writer = dict(writer="W50", drops={"g1": [True, True], "g2": [False, True]})
    tags = {"g1": ("Ámbar", "status"), "g2": ("Berilo", "pending")}
    run = dict(completed={"m1": {"project": "ámbar", "kind": "fact"}, "m2": {"kind": "pending"}})
    out = completion(run, job, writer, tags)
    assert dict(out) == dict(completed=2, completed_project=1, completed_project_right=1, completed_kind=2,
                             completed_kind_right=1, completed_bad=0)
