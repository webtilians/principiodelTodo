# INFINITO Roleplay — Tactical Engine v1

Maps drawn from data. The master describes a scene with structured operations; the server keeps it, filters it
for each player and draws it as SVG. No image generation, no SVG written by the model, no new dependency and no
game rules: distance, sight and combat are decided by the master with the system being played.

## Layers

| Layer | Where |
| --- | --- |
| Narrative | the master (`rp_get_context`, `rp_resolve_turn`) |
| World state, events, fog of war | `remote_roleplay_map.py`, stored by `remote_roleplay.py` |
| Drawing | `remote_roleplay_map_svg.py`: the same view gives the same bytes |
| Interaction | the room page (`remote_roleplay_page.py`) |

## Storage

Table `map_events(room, map, seq, body)` in `roleplay.db`. Each body is one batch of operations with its
`op_id`, turn and characters, sealed with the room key. The state is the fold of the first *v* events and the
version is *v*, so any earlier moment can be rebuilt. Backups of `roleplay.db` include it; deleting a room
deletes it. Rooms created before this have no maps and behave as before.

Limits: 20 maps per room, 400 elements and 1000 changes per map, 200 operations and 100 KB per batch,
coordinates 0–500.

## Tools

All are master only. History and replay are part of `rp_map_get` (`version` and the `history` list); there is no
separate move, reveal or history tool.

- `rp_map_create(room_id, map_id, name, width, height, ops?, unit="m", square=1.5)`
- `rp_map_update(room_id, map_id, expected_version, ops, op_id)`
- `rp_map_get(room_id, map_id?, version?, character?, measure?)`
- `rp_map_render(room_id, map_id, character?, version?)` returns the SVG
- `rp_resolve_turn(..., maps=[{map_id, expected_version, ops, op_id?}])` applies story, sheets and maps in one
  transaction
- `rp_get_context` lists the room's maps to the master

A wrong `expected_version` is refused with the current one. Repeating an `op_id` changes nothing.

## Schema

A map: `name, width, height` (grid squares), `unit`, `square` (units per square).

An element: `id, type, x, y, w, h` or `points` (lines), and optionally `name, zone, hidden, state, note,
leads_to`. `type` is one of `zone wall door passage stairs water road forest obstacle trap object label entity`.
An entity also takes `kind` (`pc npc enemy creature object`), `character` (sheet name), `hp, hp_max, show_hp,
status`.

Operations:

```json
{"op": "add", "item": {"id": "guard", "type": "zone", "name": "Sala de guardia", "x": 1, "y": 1, "w": 6, "h": 5}}
{"op": "change", "id": "bars", "set": {"state": "open"}}
{"op": "remove", "id": "bars"}
{"op": "move", "id": "aldo", "to": [10, 3], "path": [[7, 3]]}
{"op": "reveal", "ids": ["guard"], "to": ["Aldo"]}
{"op": "conceal", "ids": ["warden"], "from": ["Berta"], "forget": false}
{"op": "effect", "kind": "attack", "from": "aldo", "to": "warden", "label": "golpe"}
{"op": "map", "name": "Fortaleza", "width": 30}
```

`reveal` without `to` shows to everyone; `conceal` without `from` hides from everyone.

## Fog of war

Applied on the server, before the state, the drawing or the history leave it.

- A character sees their own token, what was revealed to them or to all, and the contents (not entities, not
  `hidden` items) of the zones they see.
- What is concealed stays at its last known position, marked as such, unless `forget` is set.
- `note`, `hidden`, `zone` and `leads_to` never reach a player. HP of others only with `show_hp`. Routes of
  others show only their two ends.
- A player who holds several characters sees the union of them. A player with no character sees only what was
  revealed to all.
- Sharing information between companions is the master's decision: reveal to the other character.
- The host sees the players' view too, and can open the full map with an explicit spoilers link.

## On the page

Zoom and pan, selection with distance in a straight line, a link to one's own sheet, health bars, status,
movement and attack/spell marks, and replay of the history. Tapping the map only writes a draft in the action
box; the master decides.

## Test results (2026-12-23)

The protocol is [INFINITO_TACTICAL_ENGINE_V1_PROTOCOL.md](INFINITO_TACTICAL_ENGINE_V1_PROTOCOL.md), committed
before the code. `tests/test_remote_roleplay_tactical_v3.py` covers its 15 checks. The page was also checked by
hand in a local server, at desktop and phone width: drawing, selection, draft of an action, replay, no console
errors, no horizontal overflow.

Not verified:

- Different AI models reading the same game. The tools return the same state to any client; no second model was
  tried.
- A real session on MERP-001. The pilot is an invented fortress with the pieces asked for (guard room, cells,
  store, stairs, drain, prisoner, reinforcements, split party); it is not the adventure's map.
- Whether players find the drawing clear.

Not in v1: walls do not block sight by themselves (`measure` reports what is in the way, the master decides),
no pathfinding, no animation between versions beyond replay and the pulsing attack marks.
