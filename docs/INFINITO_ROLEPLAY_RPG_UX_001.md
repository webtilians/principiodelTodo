# INFINITO Roleplay — RPG-UX-001 (first version)

The play loop: the master narrates, players declare freely, the master asks for rolls, the server rolls, the
master resolves and the page shows the scene. No new dependency, no API cost, no game rules in the code.

## Dice

`rp_roll_request(room_id, turn, rolls)` and `rp_roll(room_id, roll_id, cancel?)`; the logic is in
`remote_roleplay_play.py`. A roll has `id, label, character, die, count, open (none|high|low|both), modifiers,
bands, natural, public`. Initiative, resistance, opposed and coordinated manoeuvres are ordinary rolls the
master reads; a critical is a second request.

- Made by the server (`secrets`) and never changed. Asking again with the same id and turn returns it.
- A character's roll is pending until its player presses the button (or, for the host's own character, asks the
  master in chat). A roll with no character is made at once.
- A player sees their own rolls and those marked `public`, of this turn and the last one.
- A turn with pending rolls cannot be resolved.

## Master protocol

`rp_get_context` with a room returns `protocol_version`, `protocol` (the text in `PROTOCOL`), the table's
`rules` (`official, optional, agreed, ruling`), the last scene `frame` and recent rolls. A model that takes over
reads the same. The server cannot make a model obey the narration rules; it enforces dice, permissions, turn
order and what each player receives.

## Scene

`rp_resolve_turn(..., frame, rules)`. `frame`: `clock`, `dialogue [{who, line}]`, `options` (≤5, they only
draft the action), `vitals [{name, hp, hp_max, status}]`, `objectives`. All of it is seen by every player;
private things go in `private`.

## Test results (2026-12-23)

Protocol: [INFINITO_ROLEPLAY_RPG_UX_001_PROTOCOL.md](INFINITO_ROLEPLAY_RPG_UX_001_PROTOCOL.md), committed before
the code. `tests/test_remote_roleplay_ux_v3.py` covers checks 1–11. The page was checked by hand on a local
server (desktop and phone width).

Not verified: that play feels like the reference conversation, a real campaign, different models, MERP rule
correctness.

## Still to do from the request

A clock and position per separated group, a ledger of what each character knows and has been told, experience,
inventory and resources as data (today they are sheet text), tracing each change to its roll, persistent
reference pictures for characters and places, coordinated manoeuvres as one object, and the Kilamaris campaign
as a replayed reference case. On a phone the player list still sits above the story.
