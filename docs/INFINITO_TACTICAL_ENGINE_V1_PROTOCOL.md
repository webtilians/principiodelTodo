# Tactical Engine v1: acceptance protocol (frozen before the implementation)

This is product work, not a research experiment. The gate is that every check below passes as an automated test.
A check that cannot be automated is reported as not verified, never as passed. Changing a check after the
implementation starts requires saying so in the results.

## Design under test

- The structured state is the source of truth. A map is an append-only list of events; its state at version `v`
  is the fold of the first `v` events. The SVG is derived from that state and from who is looking.
- Perception belongs to the rules system, so the server never decides it: the master reveals or conceals zones
  and entities to named characters or to everyone. The server enforces what was declared.
- Only the master writes. A player's click only drafts an action text.
- No new dependency and no paid service.

## Checks

| # | Check | Pass condition |
|---|---|---|
| 1 | Persistence | A new `Table` object over the same folder reads the same state and version |
| 2 | Determinism | Same state and audience give byte-identical SVG |
| 3 | Fog of war | A player's state, SVG, history and HTTP answers hold no unrevealed name, label, coordinate or GM note |
| 4 | Split party | What is revealed to one character is absent for the others |
| 5 | Last known position | A concealed entity stays at the last position that character saw, marked as such |
| 6 | Permissions | Players and strangers cannot create, change or see the master view; master tools need the owner |
| 7 | Versions | A write with a stale version is refused and changes nothing |
| 8 | Idempotency | Repeating a write with the same operation id adds no event and moves nothing twice |
| 9 | Concurrency | Two writers on one version: exactly one succeeds |
| 10 | Atomic turn | `rp_resolve_turn` with a bad map operation changes neither the scene, the sheets nor the map |
| 11 | History | Every earlier version can be rebuilt, filtered with what the player knew then |
| 12 | Compatibility | A room without maps behaves as before; the existing Roleplay tests pass unchanged |
| 13 | Deletion and backup | Deleting a room removes its maps; a restored backup brings them back |
| 14 | System independence | The engine holds no MERP rule; a map of another system is accepted |
| 15 | Pilot | A rescue at a Rhudaur-like fortress (guard room, cells, store, stairs, drain, reinforcements, split retreat) runs through the MCP tools and two player views without leaks |

## Not covered by this protocol

Use by different AI models, a real session with people, and drawing quality are not automated. They are reported
as not verified until someone does them.
