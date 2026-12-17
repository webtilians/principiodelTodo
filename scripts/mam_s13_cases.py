"""Synthetic event pairs. Venue names are fictional identifiers."""
CASES = [
    ("reading", "Linden Loft", "Juniper Barn", "One reading lasts 45 minutes.", "I collect short stories."),
    ("swimming lesson", "Coral Basin", "Dune Pool", "One lesson includes a video review.", "I prefer outdoor pools."),
    ("interview", "Finch Tower", "Elm Works", "One interview starts at nine.", "I usually work remotely."),
    ("film premiere", "Aurora Box", "Lantern Yard", "One premiere has subtitles.", "I watch films in French."),
    ("tasting", "Willow Vault", "Granite Room", "One tasting is sold out.", "I enjoy herbal tea."),
    ("piano class", "Birch Rooms", "Ember Annex", "One class costs thirty euros.", "I own a metronome."),
    ("craft fair", "Indigo Plaza", "Marble Pier", "One fair admits dogs.", "I weave blankets."),
    ("guided walk", "Hazel Fort", "Quartz Hill", "One walk covers six kilometres.", "I use trekking poles."),
    ("talk", "Maple Forum", "Copper Atrium", "One talk will be recorded.", "I subscribe to science journals."),
    ("workshop", "Iris Depot", "Moss Studio", "One workshop provides tools.", "I repair my own furniture."),
    ("rehearsal", "Sable Theatre", "Orchid Hall", "One rehearsal was postponed.", "I sing alto."),
    ("market", "Robin Square", "Opal Arcade", "One market closes early.", "I like seasonal fruit."),
]

PHASES = ("initial", "repeat", "unrelated", "left", "right", "conflict")


def fixtures():
    for i, (kind, a, b, detail, preference) in enumerate(CASES):
        names = [a, b]
        ids = [f"e{(i*7+3)%29}", f"e{(i*7+17)%29}"]
        events = [dict(id=k, event=kind, venue=v) for k, v in zip(ids, names)]
        clues = [
            [f"That detail refers to the {kind} at {v}.",
             f"The venue for the observation was {v}.",
             f"I meant the {kind} held at {v}."][i % 3] for v in names]
        distractor = names[i % 2]
        unrelated = [
            f"I once left my umbrella near {distractor}.",
            f"My friend works across the road from {distractor}.",
            f"I like the mural outside {distractor}."][i % 3]
        updates = ["", "", unrelated, *clues, " ".join(clues[::(-1 if i % 2 else 1)])]
        for reverse in (False, True):
            for phase, update, gold in zip(PHASES, updates, [None]*3 + ids + [None], strict=True):
                yield (i, reverse, phase), dict(events=events[::-1] if reverse else events,
                    detail=detail, independent_note=preference, update=update), gold
