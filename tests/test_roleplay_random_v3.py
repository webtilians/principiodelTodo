"""A character at random is one the rules accept, over dice that are thrown once."""
import random
import re

import pytest

from src.infinito3 import remote_roleplay_merp as merp, remote_roleplay_v20 as v20
from src.infinito3.remote_roleplay import Refused, words
from src.infinito3.remote_roleplay_random import fill


@pytest.mark.parametrize("rules", (v20, merp))
def test_random_sheets_follow_the_rules_and_never_throw_a_die_again(rules):
    kinds = set()
    for seed in range(25 if rules is v20 else 120):
        rng = random.Random(seed)
        die = lambda sides: rng.randint(1, sides)
        held = merp.throw("stats", {}, {}, die) if rules is merp else {}
        for _ in range(3):
            form, now = fill(rules, held, rng, die)
            for group, found in held.items():
                assert now[group][:len(found)] == found if group in ("tough", "coins") else now[group] == found
            sheet, about = rules.build(form, now)
            words(sheet, 5000)
            top = rules.limits(form)
            assert all(top[k] >= int(v) for k, v in form.items() if k in top and v.isdecimal())
            for key, allowed in rules.choices(form, now).items():
                assert not form.get(key) or form[key] in allowed
            if rules is v20:
                assert v20.spent(form) == (v20.FREEBIES, True)
            kinds.add(about.split(" · ")[0])
            held = now
    assert len(kinds) > 8


def test_asking_many_times_never_runs_out_of_sheets():
    for seed in range(12):
        rng = random.Random(seed)
        die = lambda sides: rng.randint(1, sides)
        held = merp.throw("stats", {}, {}, die)
        for _ in range(40):
            _, held = fill(merp, held, rng, die)
        assert len(held["tough"]) <= 7


def test_random_merp_needs_its_stats_first():
    with pytest.raises(Refused, match="Primero tira"):
        fill(merp, {})


pytest.importorskip("uvicorn")
from tests.test_remote_accounts_v3 import app_session, server  # noqa: E402,F401
from tests.test_remote_memory_page_v3 import browser, csrf_of, enter  # noqa: E402
from tests.test_remote_roleplay_v3 import live  # noqa: E402,F401


def test_the_random_button_fills_the_form_and_the_sheet_can_be_made(live):  # noqa: F811
    host = live + "/memory/roleplay"
    app_session(live, [("list_memories", {})], mode="signup")
    with browser() as gm:
        enter(gm, live, "ana")
        csrf = csrf_of(gm.get(host))
        made = gm.post(host, data=dict(csrf=csrf, op="create", title="Noche", system="Vampiro: La Mascarada V20", book=""))
        assert "data-random" in made.text
        sent = dict(csrf=csrf, rid=re.search(r'name="rid" value="([a-f0-9]+)"', made.text).group(1))
        first = gm.post(host, data=dict(sent, op="random")).json()
        again = gm.post(host, data=dict(sent, op="random")).json()
        assert first["dice"] == again["dice"] and first["dice"]["blood"]
        assert gm.post(host, data=dict(sent, **again["fields"], op="check")).json()["problem"] == ""
        page = gm.post(host, data=dict(sent, **again["fields"], op="character"))
        assert page.status_code == 200 and again["fields"]["name"] in page.text
