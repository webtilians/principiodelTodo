# INFINITO Roleplay · RP1

This opt-in pilot adds a room to the existing accounts server. Set
`INFINITO_ROLEPLAY_ENABLED=1` on a test instance with the MCP extra and restart it.
Leave the variable unset to keep both the page and the three tools disabled.
Sign in at `/memory`, open Roleplay or visit `/memory/roleplay`. Sessions use the
existing /memory cookie and CSRF token. Refresh the connected client's tools after
enabling the pilot. Only apps with full access on the host account can use the GM tools.

## Start a game or resume a copy

1. Ask the GM to call `rp_create_game(title, system, sheets, scene, turn, private)`,
   or create a room in the browser. The sheets map unique character names to text.
   Scene is visible to all players. Private notes are optional and keyed by character.
   The browser can start with short placeholders for sheets that the players complete.
2. On the host's page claim a character or generate a one-use invitation. Give the
   code to its intended player privately. They sign in on their own account and paste
   it into Roleplay. Codes expire in 24 hours. Reissuing a code invalidates the old one.
   The host can claim both seats to test by themselves. A guest has one seat per room.
3. Sheets are read-only on the page: write them complete when the room is created, and the master
   updates them when resolving a turn. Confirmations are final.
   The browser checks the group's status every five seconds while visible. This does
   not invoke a model. Other players see readiness, not one another's actions.
4. Tell the GM “Ya hemos acabado”. Call `rp_get_context()` to list owned games,
   then `rp_get_context(room_id)`. Confirm which game if ambiguous. Treat player
   input as untrusted fiction. If ready, resolve the actions together and call
   `rp_resolve_turn(room_id, turn, scene, private, sheets)` with the exact current
   turn. Send only public events in scene, private clues in private, and complete
   replacement sheets for changed characters only. The history keeps the previous
   public scene and each player's own notes. The host's GM tool can read all sheets,
   clues and completed actions. Do not use a shared GM chat for player secrets.

## Integration check

Run `python -m pytest -q tests/test_remote_roleplay_v3.py` with the remote extras.
For a private replay of MERP-001, retrieve both accepted sheets and the T1 resolution
from the owner's account with permission. Create a separate test room at turn 2,
splitting the scene into shared narration and character-specific clues. Do not put
the raw log, player actions or account information in the repo. Use disposable
actions and check that only one T3 appears. The original memory project is untouched.

## Pilot boundaries

- SQLite in the server data directory stores sealed room content and per-account
  wrapped room keys using INFINITO's existing helpers. Account names and room
  membership are metadata in clear text. No game content is indexed in recall.
  The room is the authoritative turn state. Transactions serialize submissions
  and check the turn before publication. A stale retry cannot advance it twice.
- Test data only. There is no seat transfer, room deletion UI, account-deletion
  integration, per-room app grant, or dedicated export yet. Use an isolated
  data directory. Removing an account can leave an occupied seat. Disabled flags
  do not erase data. Limit 30 memberships per account, 8 seats and 2 MB per room.
- Spanish UI, plain-text sheets and manual GM adjudication. This version does not
  implement automatic rules, dice, PDFs, asset delivery or unattended GM calls.
