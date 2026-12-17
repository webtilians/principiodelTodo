"""INFINITO Desktop: INFINITO's nervous system on a Windows PC (docs/INFINITO_DESKTOP_DOSSIER_2026-11-27.md).

Phase 1 is a tray icon that says at a glance whether INFINITO works on this PC and warns when something stops working.
Phase 2 is the quick capture: Ctrl+Alt+I from anywhere, and what the person types or dictates goes to their memory as a
note of theirs. Phase 4 adds the passive sensors (sensors/), each off until the person switches it on and gives it
permission: how long the PC is in use and on which project, and how busy it is, sent as episodes, never as readings.
Phase 5 adds the planner (planner.py), also off until switched on: it lends the PC to a local model while the person is
away, and gives it back the moment they return; it sends nothing. Phase 6 adds the notifications sensor
(sensors/notifications.py), off until switched on: the notifications of the apps the person chooses (WhatsApp, mail...),
one episode per app and conversation, with whatever looks like a code or a secret dropped on the PC.
Since 0.5.2 what waits to be sent is one more check (checks.waiting), told once a day while it waits, so a session that
fails no longer lets the queue age in silence until its events are lost.
Since 0.5.3 a watchdog (watchdog.py) writes where every thread was to stall.log when the minute's look stops: on
16/12/2026 it stopped for an hour with the window still answering, and left no trace.
Since 0.5.4 the chats sensor sends every text of a conversation whole, in as many parts as it takes, one memory each
(openclaw_inbox.py): until then a conversation kept 6 texts of up to 240 characters.
The app signs in as a device (src/infinito3/remote_device_api.py), with a scope that only lets it add what it was given:
it opens no part of the memory, not even reading it. It reads only INFINITO's own files on this PC, and what the
sensors switched on read.

Run from a checkout, it finds the core (src/infinito3) and the cognitive engine (cognition/) next to it; the built
executable carries both.
"""
import sys
from pathlib import Path

VERSION = "0.5.4"
NAME = "INFINITO Desktop"

_ROOT = Path(__file__).resolve().parents[2]
for _place, _marker in ((_ROOT / "src", _ROOT / "src" / "infinito3"), (_ROOT, _ROOT / "cognition")):
    if _marker.is_dir() and str(_place) not in sys.path:
        sys.path.append(str(_place))
