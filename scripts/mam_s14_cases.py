"""Synthetic turns. The writer never receives keys or labels."""
DATA = [
    ("lecture", "Ash Arcade", "Lemon Quay", "One lecture includes a live translation.", "I read biographies."),
    ("lesson", "Cedar Manor", "Flint House", "One lesson lasts fifty minutes.", "I study early in the morning."),
    ("inspection", "Clover Farm", "Topaz Mill", "One inspection was moved forward.", "I prefer email."),
    ("showcase", "Delta Shed", "Frost Dock", "One showcase allows photography.", "I own a camera."),
    ("training session", "Lilac Park", "Silver Court", "One training session ends at dusk.", "I like warm weather."),
    ("consultation", "Mint Square", "Beryl Place", "One consultation requires a deposit.", "I keep paper receipts."),
]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def fresh():
    for i, (kind, a, b, detail, note) in enumerate(DATA):
        ids = [f"r{(11*i+7)%31}", f"r{(13*i+21)%31}"]
        days = [DAYS[i], DAYS[(i+3) % 7]]
        places = [a, b]
        for reverse in (False, True):
            def make(tag, turns, target=None, shared=False):
                events = [dict(id=ids[j], event=kind, day=days[j],
                               venue=a if shared else places[j]) for j in range(2)]
                row = dict(events=events[::-1] if reverse else events, detail=detail,
                           independent_note=note, history=turns[:-1], update=turns[-1])
                return (i, reverse, tag), row, None if target is None else ids[target]

            yield make("initial", [""])
            yield make("shared", [f"I meant the {kind} held at {a}."], shared=True)
            yield make("unrelated", [f"I bought a notebook near {places[i%2]} last year."])
            conflict = f"The detail refers to {a}. The detail refers to {b}."
            yield make("conflict", [conflict])
            for j, venue in enumerate(places):
                direct = [f"That detail refers to the {kind} at {venue}.",
                          f"The venue for the observation was {venue}.",
                          f"I meant the {kind} held at {venue}."]
                for t, text in enumerate(direct):
                    yield make(f"direct{t}-{j}", [text], j)
                yield make(f"indirect-{j}", [f"The one I meant takes place on {days[j]}."],
                           j, shared=True)
                yield make(f"corrected-{j}", [conflict,
                           f"Correction: discard both previous attributions. The detail belongs only to {venue}."], j)
                yield make(f"delayed-{j}", [
                    "I cannot remember which booking that note concerns.",
                    f"Unrelated: I saw a poster near {places[1-j]}.",
                    "I have since located my original notes.",
                    f"About the original detail: I meant the {kind} at {venue}."], j)
