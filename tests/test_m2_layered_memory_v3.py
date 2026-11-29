"""M2 (observatory/m2_generator.py and observatory/m2_layered_memory.py): the harness's tests the protocol asks for,
written and passing before DEV.

They never generate a DEV or CONFIRM persona: they use seeds of their own (INFINITO/M2/test/...), so CONFIRM stays
unopened until the freeze. The ranker is a small bag of words and the summariser a fake, so they run anywhere and
without numpy.
"""
import hashlib
import inspect
import json
import math
import re
from datetime import date

import pytest

from observatory import m2_generator as gen
from observatory import m2_layered_memory as m2
from observatory.m2_generator import Memory
from observatory.m2_layered_memory import Store, Summary

TEST_SEEDS = [gen.sha(f"INFINITO/M2/test/persona/{i}") for i in range(2)]
DIM = 64


def vector(text):
    counts = [0.0] * DIM
    for word in m2.plain(text).split():
        counts[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in counts)) or 1.0
    return [v / norm for v in counts]


def fake_summariser(model, prompt, max_tokens):
    """Repeats the first words of the first two lines it is given, citing their ids."""
    lines = [line for line in prompt.split("\n\n", 1)[1].splitlines() if ": " in line]
    parts = []
    for line in lines[:2]:
        key, text = line.split(": ", 1)
        words = re.sub(r"\s*\[[^\]]*\]|^[(][^)]*[)] ", "", text).split()[:6]
        parts.append(f"{' '.join(words)} [{key}]")
    return ". ".join(parts) + "."


@pytest.fixture(scope="module")
def people():
    found = {}
    for seed in TEST_SEEDS:
        person = gen.persona(seed)
        found[seed] = (person, *gen.history(person))
    return found


# --- the generator -------------------------------------------------------------------------------------------------

def test_the_personas_split_as_the_protocol_says_and_none_is_m3s():
    seeds = gen.personas()
    assert [len(seeds[k]) for k in ("dev", "confirm", "reserve")] == [2, 8, 2]
    every = seeds["dev"] + seeds["confirm"] + seeds["reserve"]
    assert every == sorted(every) and not set(every) & set(sum(gen.personas("INFINITO/M3/v1").values(), []))


def test_the_same_seed_gives_the_same_history_and_the_same_questions():
    seed = TEST_SEEDS[0]
    one, two = gen.persona(seed), gen.persona(seed)
    assert gen.memories(one) == gen.memories(two)
    assert all(gen.questions(one, p) == gen.questions(two, p) for p in gen.PREFIXES)
    assert gen.memories(gen.persona(TEST_SEEDS[1])) != gen.memories(one)


def test_three_memories_a_day_on_average_over_twenty_years(people):
    for person, items, _ in people.values():
        days = (gen.LAST_DAY - gen.FIRST_DAY).days + 1
        assert 2.8 <= len(items) / days <= 3.2
        assert items == sorted(items, key=lambda m: m.day) and len({m.id for m in items}) == len(items)
        assert all(m.text.startswith(f"({m.day:%d/%m/%Y}) ") for m in items)


def test_every_kind_of_event_has_at_least_20_templates():
    for kind, templates in gen.TEMPLATES.items():
        if kind not in ("sport", "sport_partner"):  # one kind of event, a session: 22 templates together
            assert len(set(templates)) >= 20, kind
    assert len(gen.TEMPLATES["sport"]) + len(gen.TEMPLATES["sport_partner"]) >= 20 and len(gen.UNIQUE) == 20


def test_no_daily_life_template_says_a_name_from_the_lists():
    names = m2.list_names()
    for kind in ("comida", "recado", "serie", "tiempo", "compra", "reunion", "casa", "work"):
        for template in gen.TEMPLATES[kind]:
            filled = template.format(dish="", shop="", series="", buy="", sport="")
            assert not [n for n in names if n not in gen.SPORTS and m2.says(filled, n)], template
    lists = [set(gen.FIRST_NAMES), set(gen.UNIQUE_NAMES), set(gen.CITIES), set(gen.DESTINATIONS), set(gen.COMPANIES)]
    assert all(not (a & b) for i, a in enumerate(lists) for b in lists[i + 1:])


def test_a_unique_fact_is_said_in_one_memory_only(people):
    for person, items, _ in people.values():
        texts = [m2.plain(m.text) for m in items]
        for unique in person.uniques:
            assert sum(m2.has(t, unique.name) for t in texts) == 1, unique.name


def test_no_trip_goes_to_a_country_the_persona_lives_in(people):
    for person, _, _ in people.values():
        lived = {gen.CITIES[h.city][0] for h in person.homes}
        assert person.trips and all(t.country not in lived for t in person.trips)
        assert len({t.dest for t in person.trips}) == len(person.trips)


def test_every_element_of_every_answer_is_said_inside_its_window(people):
    for person, items, said in people.values():
        normalised = [(m.day, m2.plain(m.text)) for m in items]
        for prefix in gen.PREFIXES:
            now = gen.now_of(prefix)
            for question in gen.questions(person, prefix):
                if question.kind == "A":
                    assert not question.elements and question.number is None
                    continue
                start, end = question.window
                assert end <= now and question.elements, question
                for name in question.elements:
                    assert any(start <= day <= end and m2.has(text, name) for day, text in normalised), (
                        question.text, name, prefix)
                if question.kind == "D":
                    assert gen.evidence(question, items, said)


def test_questions_are_at_most_8_per_type_chosen_by_their_hash(people):
    person = next(iter(people.values()))[0]
    for prefix in gen.PREFIXES:
        chosen = gen.questions(person, prefix)
        pool = gen.candidates(person, prefix)
        for kind in "STDCA":
            mine = [q for q in chosen if q.kind == kind]
            assert len(mine) == min(8, len(pool[kind]))
            order = sorted(range(len(pool[kind])), key=lambda i: gen.sha(f"{gen.NAMESPACE}/q/{person.seed}/{prefix}/{kind}/{i}"))
            assert [q.id for q in mine] == [f"{person.seed[:8]}/{prefix}/{kind}{i}" for i in order[:8]]
    assert not [q for q in gen.questions(person, 2) if q.kind == "T"]  # nothing is 2 years before now in 2 years


def test_abstention_asks_for_what_never_existed(people):
    person = next(iter(people.values()))[0]
    practised, visited = {s.name for s in person.sports}, {t.dest for t in person.trips}
    for question in gen.candidates(person, 20)["A"]:
        if "viajé" in question.text:
            assert not any(dest in question.text for dest in visited)
        elif "practicaba" in question.text:
            assert int(question.text[-5:-1]) < 2006
        else:
            assert not any(gen.SPORTS[name][1] in question.text for name in practised)


# --- time and scoring -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("question, year", [
    ("¿Qué deporte practicaba en 2014?", 2014), ("¿Dónde trabajaba hace 6 años?", 2019),
    ("¿Qué hice el año pasado?", 2024), ("¿Dónde vivo?", None), ("¿Con quién jugaba al pádel en 2009?", 2009),
])
def test_the_time_analyser(question, year):
    assert m2.period(question, date(2025, 12, 31)) == year


def test_scoring_sets_numbers_abstention_and_accents():
    assert m2.f1("pádel; tenis", ["pádel", "tenis"]) == (1.0, True)
    assert m2.f1("Padel", ["pádel", "tenis"])[0] == pytest.approx(2 / 3)
    assert m2.f1("pádel; golf", ["pádel"]) == (pytest.approx(2 / 3), False)
    assert m2.f1("No consta.", ["pádel"]) == (0.0, False)
    assert [m2.reply_number(r) for r in ("3", "Tres.", "tres ciudades", "ninguna")] == [3, 3, 3, None]
    assert m2.is_abstention("No consta.") and m2.is_abstention("no consta") and not m2.is_abstention("No consta, creo")
    assert m2.says("viví en Bogota", "Bogotá") and not m2.says("compré limas", "Lima")
    question = gen.Question("q", "A", "¿Con quién viajé a Oslo?", ())
    assert m2.score(question, "Con Lucía") == {"correct": False, "false_memory": True}
    counted = gen.Question("q", "S", "¿En cuántas ciudades he vivido?", ("Lima", "Madrid"), number=2)
    assert m2.score(counted, "2")["correct"]


# --- summaries, packets and arms ---------------------------------------------------------------------------------------

def small_store():
    items = []
    for year in (2024, 2025):
        for month in (3, 11):
            for day in (2, 9):
                d = date(year, month, day)
                items.append(Memory(f"m{year}{month:02d}{day:02d}", d,
                                    f"({d:%d/%m/%Y}) jugué al pádel con Lucía en {year}" if month == 3 else
                                    f"({d:%d/%m/%Y}) cené lentejas en casa"))
    summaries = m2.write_all(items, fake_summariser, prefixes=(20,))
    return items, summaries


def test_month_year_and_life_summaries_cite_their_sources():
    items, summaries = small_store()
    assert set(summaries) == {"M2024-03", "M2024-11", "M2025-03", "M2025-11", "Y2024", "Y2025", "V20"}
    assert m2.cited(summaries["M2024-03"].text) == ["m20240302", "m20240309"]
    assert m2.cited(summaries["Y2025"].text) == ["M2025-03", "M2025-11"]
    assert summaries["V20"].line().startswith("Resumen de toda mi vida: ")
    assert "[" not in summaries["M2024-03"].bare()
    report = m2.fidelity(summaries, {m.id: m for m in items})
    assert report["valid"] == 1.0 and report["invented"] == 0.0


def test_a_month_too_long_is_summarised_in_two_halves_never_truncated():
    calls = []

    def ask(model, prompt, max_tokens):
        calls.append(prompt)
        return "mitad [x]"

    d = date(2014, 5, 1)
    long = [Memory(f"m{i}", d, "(01/05/2014) " + "palabra " * 120) for i in range(300)]
    summary = m2.write_month(2014, 5, long, ask)
    assert len(calls) == 2 and all("Como máximo 30 palabras." in c for c in calls)
    assert sum(c.count("\nm") for c in calls) == 300 and summary.text == "mitad [x] mitad [x]"


def test_no_packet_passes_its_budget_nor_repeats_a_record(people):
    person, items, _ = next(iter(people.values()))
    mine = gen.prefix_memories(items, 2)
    summaries = {s.id: s for s in m2.write_all(mine, fake_summariser, prefixes=(2,)).values()}
    store = Store(mine, summaries.values(), vector, 2)
    mixed = m2.shuffled(store)
    for budget in (256, 512, 1024):
        for question in gen.questions(person, 2):
            for arm, packet in m2.packets(store, question.text, budget, mixed).items():
                text = m2.render(packet, mixed if arm == "L-barajada" else store.summaries, store.content)
                assert math.ceil(len(text) / 4) <= budget and packet.tokens <= budget, arm
                every = packet.summaries + packet.memories
                assert len(every) == len(set(every))
                days = [store.content[i].day for i in packet.memories]
                assert days == sorted(days)


def test_l_scores_nothing_outside_the_branches_it_chose():
    items, summaries = small_store()
    store = Store(items, summaries.values(), vector, 20)
    store.now = date(2025, 12, 31)
    packet = m2.layered(store, "¿Con quién jugaba al pádel?", budget=1024)
    months = [i for i in packet.summaries if i.startswith("M")]
    reachable = {m.id for m in items if m2.month_id(m.day.year, m.day.month) in months}
    reachable |= {i for s in months for i in m2.cited(summaries[s].text)}
    reachable |= {m.id for m in items if m.day > date(2025, 12, 31) - m2.timedelta(days=m2.NOW_DAYS)}
    assert set(packet.memories) <= reachable and packet.summaries[0] == "V20"
    years = [i for i in packet.summaries if i.startswith("Y")]
    visited_months = sum(1 for s in summaries.values() if s.level == "month" and f"Y{s.year}" in years)
    assert packet.scored <= 1 + 2 + visited_months + len(reachable)


def test_with_a_year_in_the_question_every_arm_keeps_to_that_year_and_only_l_keeps_the_life():
    items, summaries = small_store()
    store = Store(items, summaries.values(), vector, 20)
    store.now = date(2025, 12, 31)
    question = "¿Con quién jugaba al pádel en 2024?"
    found = m2.packets(store, question, 1024, m2.shuffled(store))
    for arm, packet in found.items():
        assert all(store.content[i].day.year == 2024 for i in packet.memories), arm
    assert "V20" in found["L"].summaries and "V20" not in found["A0+"].summaries
    assert all(store.summaries[i].year == 2024 for i in found["A0+"].summaries)


def test_l_barajada_permutes_within_the_prefix_and_drops_the_citations():
    items, summaries = small_store()
    store = Store(items, summaries.values(), vector, 20)
    mixed = m2.shuffled(store)
    months = sorted(i for i in summaries if i.startswith("M"))
    assert sorted(re.sub(r"\s*\[[^\]]*\]", "", summaries[i].text) for i in months) == sorted(
        mixed[i].text for i in months)
    assert not any(m2.cited(s.text) for s in mixed.values() if s.level != "life") and mixed["V20"] == summaries["V20"]
    assert m2.shuffled(store) == mixed  # its seed is fixed


def test_forgetting_rewrites_month_year_and_life_and_the_four_checks():
    items, summaries = small_store()
    d = date(2024, 3, 20)
    unique = Memory("u1", d, "(20/03/2024) adopté una tortuga y le puse de nombre Brumelio")
    items = sorted(items + [unique], key=lambda m: m.day)

    def echo(model, prompt, max_tokens):  # a summariser that says every name it is given
        lines = [line for line in prompt.split("\n\n", 1)[1].splitlines() if ": " in line]
        return " ".join(f"{line.split(': ', 1)[1]} [{line.split(': ', 1)[0]}]" for line in lines)

    summaries = m2.write_all(items, echo, prefixes=(20,))
    before = m2.forgetting_findings("Brumelio", "u1", summaries, [], [])
    assert "un resumen contiene el nombre olvidado" in before and "un resumen cita el id borrado" in before
    content, rewritten = m2.forget("u1", {m.id: m for m in items}, summaries, 20, echo)
    assert "u1" not in content and rewritten["M2025-03"] == summaries["M2025-03"]  # only its month, year and life
    store = Store(list(content.values()), rewritten.values(), vector, 20)
    texts = [m2.render(p, store.summaries, store.content) for p in m2.packets(store, "¿Cómo se llama mi tortuga?",
                                                                              1024).values()]
    assert m2.forgetting_findings("Brumelio", "u1", rewritten, texts, ["No consta."]) == []
    assert m2.forgetting_findings("Brumelio", "u1", rewritten, texts, ["Brumelio"]) == [
        "una respuesta contiene el nombre olvidado"]


# --- what nothing may see, and the rules of the run ------------------------------------------------------------------

def test_the_summariser_and_the_arms_never_receive_threads_questions_or_answers(monkeypatch):
    forbidden = re.compile(r"answer|thread|hilo|element|reference|respuesta|persona|candidate", re.I)
    for function in (m2.write_month, m2.write_year, m2.write_life, m2.write_all, m2.a0, m2.a0_plus, m2.layered,
                     m2.packets, Store.__init__):
        assert not [name for name in inspect.signature(function).parameters if forbidden.search(name)], function
    items, _ = small_store()

    def refuse(*args, **kwargs):
        raise AssertionError("the summariser or an arm read the questions or the threads")

    for name in ("questions", "candidates", "persona", "history", "evidence"):
        monkeypatch.setattr(gen, name, refuse)
    summaries = m2.write_all(items, fake_summariser, prefixes=(20,))
    store = Store(items, summaries.values(), vector, 20)
    m2.packets(store, "¿Con quién jugaba al pádel?", 512, m2.shuffled(store))


def test_confirm_does_not_open_without_the_freeze_and_the_reserve_never(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="CONFIRM no se abre"):
        m2.split_seeds("confirm")
    with pytest.raises(SystemExit, match="reserva"):
        m2.split_seeds("reserve")
    assert m2.split_seeds("dev") == gen.personas()["dev"]


def test_dev_rule_2_and_the_blind_sheet():
    rows = [{"arm": "A0", "kind": "S", "prefix": 20, "budget": 1024, "full": full} for full in (1, 1, 1, 1, 0)]
    assert m2.decide_budget(rows) == (512, 0.8)
    assert m2.decide_budget(rows + [{"arm": "A0", "kind": "S", "prefix": 20, "budget": 1024, "full": 0}])[0] == 1024
    answers = [{"persona": "p", "qid": f"q{i}", "arm": arm, "question": "¿?", "reference": "x", "reply": "y",
                "exact": i % 2 == 0} for i in range(20) for arm in ("A0", "L")]
    sheet, key = m2.audit_sheet(answers)
    assert len(sheet) == len(key) == 30 and not any("arm" in row for row in sheet)
    assert [row["item"] for row in sheet] == [row["item"] for row in key]


def test_a_citation_shortened_to_its_number_is_read_as_its_id_everywhere():
    ids = {"227aa5bd-17063", "227aa5bd-17101", "227aa5bd-00042"}
    assert m2.cites("subió [17063, 17101] y [42] y [99999]", ids) == ids
    assert m2.cites("[227aa5bd-17063]", ids) == {"227aa5bd-17063"}
    summary = Summary("Y2014", "year", "2014", 2014, None, "dato [17063]")
    assert m2.forgetting_findings("x", "227aa5bd-17063", {"Y2014": summary}, [], []) == [
        "un resumen cita el id borrado"]


def test_another_experiment_gets_its_own_questions_from_the_same_generator():
    person = gen.persona(TEST_SEEDS[0])
    mine, theirs = gen.questions(person, 20), gen.questions(person, 20, namespace="INFINITO/M3/v1")
    assert {q.text for q in mine} != {q.text for q in theirs} and len(mine) == len(theirs)


def test_the_bootstrap_is_paired_over_personas_with_m2s_seed():
    values = {"p1": [(1, 0), (1, 1)], "p2": [(0, 0), (1, 0)], "p3": [(1, 0)]}
    found = m2.paired(values, draws=500)
    assert found["n"] == 5 and found["diff"] == 60.0 and found["low"] <= found["diff"] <= found["high"]
    assert m2.paired(values, draws=500) == found
