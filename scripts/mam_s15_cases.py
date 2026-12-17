"""Synthetic ground truth. Only session strings cross the writer interface."""
from itertools import permutations

DATA = [
    ("auction", "Lark Pavilion", "Cobalt Loft", "One auction requires a deposit", "I collect old maps"),
    ("seminar", "Falcon Rooms", "Dahlia Centre", "One seminar includes lunch", "I prefer tea"),
    ("recital", "Pearl Stage", "Cypress Hall", "One recital is livestreamed", "I play the flute"),
    ("tour", "Spruce Fort", "Indigo Castle", "One tour takes ninety minutes", "I enjoy architecture"),
    ("class", "Peach Studio", "Elm Foundry", "One class provides gloves", "I use recycled paper"),
    ("screening", "Poppy Cinema", "Bronze House", "One screening has captions", "I prefer documentaries"),
    ("meeting", "Fennel Tower", "Ruby Hub", "One meeting needs a translator", "I speak Dutch"),
    ("exhibition", "Birch Gallery", "Quartz Depot", "One exhibition allows cameras", "I photograph birds"),
    ("race", "Pine Track", "Tide Circuit", "One race has a waiting list", "I own a tandem"),
    ("rehearsal", "Olive Yard", "Amber Chapel", "One rehearsal ends early", "I like choral music"),
    ("workshop", "Bay Annex", "Plum Mill", "One workshop offers childcare", "I make ceramics"),
    ("lecture", "Fern Forum", "Brick Atrium", "One lecture is free", "I read science fiction"),
]
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def cases():
    orders = list(permutations(range(3)))
    for i, (kind, a, b, detail, note) in enumerate(DATA):
        d, e = DAYS[i % 7], DAYS[(i+2) % 7]
        t, u = ("09:00", "16:30") if i % 2 == 0 else ("18:15", "11:45")
        gold = [(a, d, t), (b, d, t), (a, e, u)]
        x, y, z = [f"{kind} at {gold[j][0]} on {gold[j][1]} at {gold[j][2]}"
                   for j in orders[i % 6]]
        intro = [
            f"My diary lists a {x}, a {y} and a {z}. {detail}, and {note}.",
            f"{note}. I am tracking a {x} plus a {y}. {detail}. I also have a {z} on my calendar.",
            f"Please remember the {x} and the {y}, along with the {z}. {note}, but {detail}.",
        ][i % 3]
        intro = intro.replace("a auction", "an auction").replace("a exhibition", "an exhibition")
        intro += " I considered another at Slate Lodge on Friday at 12:10 but never booked it."
        def clue(j):
            venue, day, hour = gold[j]
            return [f"{venue} on {day} at {hour}", venue, f"the {hour} slot"][j]
        first, last = i % 3, (i+1) % 3
        sessions = [
            intro,
            f"Unrelated to that note, my cousin lives near {b}.",
            f"About that detail from my calendar, I meant {clue(first)}.",
            f"I found another record assigning that same detail to {clue(last)}. "
            "I don't know which record is right.",
            f"Correction after checking the original schedule: disregard my previous "
            f"assignments. That detail applies only to {clue(last)}.",
        ]
        yield sessions, gold, detail, note, [None, None, gold[first], None, gold[last]]
