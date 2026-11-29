"""M3, part B (observatory/m3_local_labels.py): the harness's tests the protocol asks for before DEV.

The labeller is a recorded fake and the ranker a small bag of words, so every rule runs anywhere and without numpy:
the seeds, the weeks, the shape and reading of labels, the incremental labelling (never a memory twice, never going
back, one retry alone, «sin-etiqueta»), the budget, the pyramid scoring nothing outside its branches, the flat
reserve, the shuffled control, τ, the forgetting cascade, that nothing sees what it must not, and the labeller's calls
through INFINITO Desktop's window.
"""
import hashlib
import inspect
import json
import math
import random
import re
from datetime import date, timedelta

import pytest

from observatory import m3_local_labels as m3
from observatory.m3_local_labels import Labels, Memory, Search
from tests.test_cognition_local_v3 import FakeOllama, publish

DIM = 64


def vector(text):
    """A bag of words hashed into 64 numbers, normalised: close texts share words."""
    counts = [0.0] * DIM
    for word in re.findall(r"\w+", m3.plain(text)):
        counts[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(value * value for value in counts)) or 1.0
    return [value / norm for value in counts]


def history(days=21, start=date(2014, 3, 3)):
    """Three memories a day: pádel on Mondays, work on weekdays, the rest daily life."""
    found = []
    for offset in range(days):
        day = start + timedelta(days=offset)
        texts = ["vi una serie en casa y cené pasta", "compré fruta en el mercado del barrio"]
        if day.weekday() == 0:
            texts.append("jugué al pádel en el club con mi compañero")
        elif day.weekday() < 5:
            texts.append("reunión de trabajo en la oficina sobre el proyecto")
        for index, text in enumerate(texts):
            found.append(Memory(f"m{offset:03d}{index}", day, f"({day:%d/%m/%Y}) {text}"))
    return found


def label_of(text):
    if "pádel" in text:
        return "deporte/pádel; ocio/club"
    if "trabajo" in text:
        return "trabajo/reuniones"
    if "serie" in text:
        return "ocio/series; casa/cenas"
    return "compras/mercado"


class Labeller:
    """A recorded labeller: answers each prompt from its memories' words, and keeps every prompt it was sent."""

    def __init__(self, skip=()):
        self.prompts, self.skip = [], set(skip)

    def __call__(self, key, text):
        self.prompts.append((key, text))
        lines = []
        for line in text.split("Recuerdos:\n", 1)[1].splitlines():
            if ": " in line:
                memory_id, body = line.split(": ", 1)
                if memory_id not in self.skip:
                    lines.append(f"{memory_id}: {label_of(body)}")
        return "\n".join(lines)


def sent_ids(prompt_text):
    return [line.split(": ", 1)[0] for line in prompt_text.split("Recuerdos:\n", 1)[1].splitlines() if ": " in line]


# --- seeds and weeks -----------------------------------------------------------------------------------------------------

def test_m3s_personas_are_its_own_and_split_as_the_protocol_says():
    seeds = m3.personas()
    assert [len(seeds[part]) for part in ("dev", "confirm", "reserve")] == [2, 8, 2]
    every = seeds["dev"] + seeds["confirm"] + seeds["reserve"]
    assert every == sorted(every) and len(set(every)) == 12
    assert not set(every) & set(sum(m3.personas("INFINITO/M2/v1").values(), []))  # none of M2's


def test_the_history_is_labelled_by_iso_weeks_in_order():
    memories = [Memory("b", date(2014, 12, 29), "x"), Memory("a", date(2014, 12, 28), "y"),
                Memory("c", date(2015, 1, 4), "z")]
    assert [(week, [m.id for m in batch]) for week, batch in m3.weeks(memories)] == [
        ("2014-W52", ["a"]), ("2015-W01", ["b", "c"])]  # 29/12/2014 is already week 1 of 2015


# --- labels: shape, reading and the list ---------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, shaped", [
    ("Deporte/Pádel", "deporte/pádel"), ("  **ocio / series**. ", "ocio/series"),
    ("trabajo/reuniones de equipo", "trabajo/reuniones de equipo"), ("deporte", None), ("a/b/c", None),
    ("salud/lesión de rodilla izquierda", None), ("x" * 30 + "/" + "y" * 10, None), ("/series", None),
])
def test_a_label_has_the_protocols_shape_or_is_dropped(raw, shaped):
    assert m3.label(raw) == shaped


def test_the_answer_is_read_for_the_weeks_ids_only():
    answer = ("m1: deporte/pádel; ocio/club; viajes/playa; casa/cenas\n- m2: Trabajo/Reuniones\n"
              "**m3**: sin forma; deporte\nm9: otro/id\nm1: tarde/repetida\n2. m4: compras/mercado, casa/limpieza")
    assert m3.parse(answer, ["m1", "m2", "m3", "m4"]) == {
        "m1": ["deporte/pádel", "ocio/club", "viajes/playa"], "m2": ["trabajo/reuniones"],
        "m4": ["compras/mercado", "casa/limpieza"]}


def test_the_prompt_is_the_fixed_instruction_the_list_and_the_week():
    batch = [Memory("m1", date(2014, 3, 3), "(03/03/2014) jugué al pádel")]
    first = m3.prompt([], batch)
    assert first.startswith(m3.INSTRUCTION) and "(ninguna todavía)" in first
    assert first.endswith("Recuerdos:\nm1: (03/03/2014) jugué al pádel\n")
    assert "Etiquetas que ya existen:\ndeporte/pádel\nocio/club\n" in m3.prompt(["deporte/pádel", "ocio/club"], batch)


def test_the_labeller_sees_every_label_up_to_300_then_the_most_used():
    labels = Labels()
    for index in range(301):
        labels.assign(f"m{index}", [f"tema/{index}"], "2014-W10", "test")
    labels.assign("extra", ["tema/300"], "2014-W10", "test")  # the last label is now the most used
    listed = labels.listed()
    assert len(listed) == 300 and listed[0] == "tema/300" and listed[1:4] == ["tema/0", "tema/1", "tema/2"]
    assert "tema/299" not in listed
    small = Labels()
    small.assign("a", ["b/c", "a/z"], "w", "test")
    assert small.listed() == ["b/c", "a/z"]  # by first appearance


# --- the incremental labelling -------------------------------------------------------------------------------------------

def test_the_labeller_never_sees_a_memory_twice_nor_one_of_an_earlier_week():
    memories = history()
    fake = Labeller()
    labels = m3.label_history(memories, fake)
    seen = [memory_id for _, text in fake.prompts for memory_id in sent_ids(text)]
    assert len(seen) == len(set(seen)) == len(memories)
    weeks_sent = [key for key, _ in fake.prompts]
    assert weeks_sent == sorted(weeks_sent) and len(weeks_sent) == 3
    assert set(labels.of) == {m.id for m in memories} and not labels.unlabelled
    assert labels.provenance["m0000"] == {"origin": "inferred", "sources": ["m0000"], "model": m3.LABELLER,
                                          "week": "2014-W10"}
    assert "(ninguna todavía)" in fake.prompts[0][1] and "deporte/pádel" in fake.prompts[1][1]  # the list grows


def test_a_memory_left_without_a_label_is_asked_once_alone_then_goes_to_sin_etiqueta():
    memories = history(days=7)
    fake = Labeller(skip={"m0010"})
    labels = m3.label_history(memories, fake)
    alone = [(key, sent_ids(text)) for key, text in fake.prompts if "/" in key]
    assert alone == [("2014-W10/m0010", ["m0010"])]
    assert labels.of["m0010"] == [] and labels.unlabelled == {"m0010"}


def test_a_run_that_stopped_carries_on_and_never_goes_back(tmp_path):
    memories = history()
    path = tmp_path / "labels.json"
    first = Labeller()
    done = m3.label_history([m for m in memories if m.day < date(2014, 3, 10)], first, save=m3.save_labels(path))
    again = Labeller()
    resumed = m3.label_history(memories, again, labels=m3.load_labels(path), save=m3.save_labels(path))
    assert [key for key, _ in again.prompts] == ["2014-W11", "2014-W12"] and set(done.of) <= set(resumed.of)
    late = Memory("late", date(2014, 3, 4), "(04/03/2014) un recuerdo que llega tarde")
    with pytest.raises(ValueError, match="never goes back"):
        m3.label_history(memories + [late], Labeller(), labels=m3.load_labels(path))
    with pytest.raises(ValueError, match="never labels twice"):
        resumed.assign("m0000", ["a/b"], "2014-W12", "test")


def test_the_same_answers_give_the_same_labels_and_the_same_packets():
    memories = history()
    one, two = m3.label_history(memories, Labeller()), m3.label_history(memories, Labeller())
    assert one.to_json() == two.to_json()
    for question in ("¿con quién jugaba al pádel?", "¿qué series veía?"):
        packets = [Search(question, memories, labels, vector, budget=128) for labels in (one, two)]
        assert packets[0].pyramid(0.0).ids == packets[1].pyramid(0.0).ids
        assert packets[0].a0e().ids == packets[1].a0e().ids


# --- the arms --------------------------------------------------------------------------------------------------------------

@pytest.fixture
def store():
    memories = history()
    return memories, m3.label_history(memories, Labeller())


def test_no_packet_passes_its_budget_nor_repeats_a_memory(store):
    memories, labels = store
    generator = random.Random(1)
    for budget in (40, 128, 512, 1024):
        for question in ("¿con quién jugaba al pádel?", "¿qué compraba en el mercado?", "¿de qué eran las reuniones?"):
            available = generator.sample(memories, 40)
            search = Search(question, available, labels, vector, budget=budget)
            for packet in (search.a0(), search.a0e(), search.pyramid(0.0), search.pyramid(0.0, reserve=True),
                           Search(question, available, m3.shuffled(labels), vector, budget).pyramid(0.0)):
                text = m3.render(packet, search.content)
                assert math.ceil(len(text) / 4) <= budget and packet.tokens <= budget
                assert len(packet.ids) == len(set(packet.ids)) and set(packet.ids) <= {m.id for m in available}
                days = [search.content[i].day for i in packet.ids]
                assert days == sorted(days)  # the reader sees them in date order


def test_the_pyramid_scores_nothing_outside_the_branches_it_chose():
    day = date(2014, 3, 3)
    memories = [Memory("p1", day, "(03/03/2014) pádel con Luis"), Memory("p2", day, "(03/03/2014) pádel en el club"),
                Memory("w1", day, "(03/03/2014) reunión de trabajo"), Memory("c1", day, "(03/03/2014) cena en casa")]
    labels = Labels()
    labels.assign("p1", ["deporte/pádel"], "2014-W10", "test")
    labels.assign("p2", ["deporte/pádel", "ocio/club"], "2014-W10", "test")
    labels.assign("w1", ["trabajo/reuniones"], "2014-W10", "test")
    labels.assign("c1", ["casa/cenas"], "2014-W10", "test")
    search = Search("pádel", memories, labels, vector, budget=1024)
    packet = search.pyramid(0.0)
    leaves, cost = search._leaves()
    chosen = {name for name, _ in leaves}
    reachable = {m for name in chosen for m in labels.members()[name]}
    assert set(packet.ids) <= reachable and all(route.startswith("subtema ") for route in packet.routes.values())
    assert packet.scored == cost + len(reachable) and not packet.fallback
    assert cost == 4 + 3  # four themes, then the one subtopic of each of the best three
    small = Search("pádel", memories[:2], labels, vector, budget=1024).pyramid(0.0)
    assert small.scored == 2 + 2 + 2  # with two memories in the period, only their two labels and themes count


def test_with_labels_that_do_not_match_the_question_it_goes_back_to_flat(store):
    memories, labels = store
    search = Search("¿con quién jugaba al pádel?", memories, labels, vector, budget=256)
    packet = search.pyramid(tau=2.0)  # no similarity reaches 2
    assert packet.fallback and packet.ids == search.a0().ids and packet.best_leaf is not None


def test_the_reserve_fills_only_what_the_pyramid_left_of_its_three_quarters(store):
    memories, labels = store
    search = Search("¿con quién jugaba al pádel?", memories, labels, vector, budget=256)
    packet = search.pyramid(0.0, reserve=True)
    from_labels = [i for i in packet.ids if packet.routes[i].startswith("subtema ")]
    text = "\n".join(search.content[i].text for i in sorted(from_labels, key=packet.ids.index))
    assert math.ceil(len(text) / 4) <= int(256 * m3.RESERVE_SHARE)
    assert any(route == "reserva plana" for route in packet.routes.values())
    assert packet.scored >= len(memories)  # the reserve scores everything: it saves nothing


def test_a0e_changes_the_order_only_and_its_packet_shows_the_text_alone(store):
    memories, labels = store
    search = Search("deporte", memories, labels, vector, budget=256)
    text = m3.render(search.a0e(), search.content)
    assert "deporte/pádel" not in text and "·" not in text
    assert m3.labelled_text(memories[0], labels).endswith(" · " + memories[0].text)


def test_precomputed_vectors_give_the_same_packets(store):
    memories, labels = store
    texts = {m.id: vector(m.text) for m in memories}
    labelled = {m.id: vector(m3.labelled_text(m, labels)) for m in memories}
    plain_search = Search("pádel", memories, labels, vector, budget=256)
    fast = Search("pádel", memories, labels, vector, budget=256, texts=texts, labelled=labelled)
    assert fast.a0().ids == plain_search.a0().ids and fast.a0e().ids == plain_search.a0e().ids
    assert fast.pyramid(0.0).ids == plain_search.pyramid(0.0).ids


def test_the_shuffled_control_keeps_every_count_and_moves_the_labels(store):
    _, labels = store
    mixed = m3.shuffled(labels)
    assert {m: len(v) for m, v in mixed.of.items()} == {m: len(v) for m, v in labels.of.items()}
    assert mixed.counts() == labels.counts() and mixed.of != labels.of
    assert all(len(v) == len(set(v)) for v in mixed.of.values())
    assert m3.shuffled(labels).of == mixed.of  # its seed is fixed


def test_tau_is_the_nearest_rank_tenth_percentile():
    assert m3.tau([0.5] * 9 + [0.1]) == 0.1
    assert m3.tau([i / 100 for i in range(100)]) == 0.09
    with pytest.raises(ValueError):
        m3.tau([])


# --- forgetting ------------------------------------------------------------------------------------------------------------

def test_forgetting_takes_the_labels_and_a_label_left_without_memories():
    labels = Labels()
    labels.assign("u1", ["viajes/zanzíbar", "ocio/playa"], "2014-W10", "test")
    labels.assign("o1", ["ocio/playa"], "2014-W10", "test")
    labels.forget("u1")
    assert "viajes/zanzíbar" not in labels.first and labels.counts() == {"ocio/playa": 1}
    assert m3.forgetting_findings(labels, {"u1"}, "Zanzíbar", ["(1/1/2014) fui a la playa"], ["No consta."]) == []
    leaked = Labels()
    leaked.assign("o2", ["viajes/zanzibar"], "2014-W10", "test")  # another memory carries the name in a label
    assert m3.forgetting_findings(leaked, {"u1"}, "Zanzíbar", ["fui a Zanzibar"], ["Zanzíbar"]) == [
        "una etiqueta que queda contiene el nombre", "un paquete contiene el nombre",
        "una respuesta contiene el nombre"]


# --- what nothing may see, and the labeller's calls ------------------------------------------------------------------------

def test_the_labeller_and_the_arms_never_receive_threads_answers_or_categories():
    forbidden = re.compile(r"answer|thread|hilo|categor|reference|respuesta|gold", re.I)
    for function in (m3.label_history, m3.prompt, m3.parse, Search.__init__, Search.pyramid, m3.shuffled):
        assert not [name for name in inspect.signature(function).parameters if forbidden.search(name)]
    assert set(Memory.__dataclass_fields__) == {"id", "day", "text"}


def test_the_labellers_calls_go_through_infinito_desktops_window(tmp_path):
    fake = FakeOllama(words=3, delay=0.01)
    try:
        desktop = tmp_path / "desktop"
        publish(desktop)
        ask = m3.windowed(cognition=tmp_path / "cognition", desktop=desktop, log=tmp_path / "local.jsonl",
                          base=fake.base, check_every=0.02)
        assert ask("2014-W10", "hola") == "w0 w1 w2 "
        assert fake.prompts[0]["model"] == m3.LABELLER and fake.prompts[0]["options"] == m3.OPTIONS
        events = [json.loads(line)["event"] for line in (tmp_path / "local.jsonl").read_text(
            encoding="utf-8").splitlines()]
        assert events == ["start", "done"]
    finally:
        fake.close()
