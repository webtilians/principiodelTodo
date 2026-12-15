"""Sensor 5 (OC-02): the chats OpenClaw sees on this PC, WhatsApp first (chat.messages).

OpenClaw's WhatsApp channel, with INFINITO's collector plugin, hands each message to INFINITO's inbox on this PC
(src/infinito3/openclaw_inbox.py), which joins the messages of one conversation into an episode. This sensor takes the
episodes that closed, once a minute, as Device API events for the sealed queue; the server writes their words
(src/infinito3/remote_device_chat.py). It opens the inbox only if the collector ever ran here: it makes no file.

As the notifications sensor: its first look only marks where it starts, so nothing from before it was switched on is
ever sent; switched off, what waited goes unsent; a pause or the app closing hands over what was already a
conversation, and what arrives until it looks again is dropped. The texts go only if the person chose them.
"""
import sqlite3
from typing import List

CAPABILITY = "chat.messages"


class Chats:
    """Where the sensor stands: since when it looks (None: it has not looked since it was off or paused)."""

    def __init__(self, folder=None):
        self.folder, self.since, self.texts = folder, None, False
        self._inbox = None

    def inbox(self):
        if self._inbox is None:
            from infinito3.openclaw_inbox import Inbox

            if not Inbox.present(self.folder):
                return None
            self._inbox = Inbox(self.folder)
        return self._inbox

    def look(self, on: bool, texts: bool, device_id: str, zone, now: float) -> List[dict]:
        """One minute's look: the events of the conversations that closed. Never raises: what cannot be read now
        waits in the inbox for the next look."""
        try:
            inbox = self.inbox()
            if not on:
                if self.since is not None and inbox is not None:
                    inbox.discard(now)
                self.since = None
                return []
            if inbox is None:
                return []
            self.texts = bool(texts)
            if self.since is None:
                inbox.discard(now)  # nothing from before it looked is ever sent
                self.since = now
                return []
            return inbox.take_closed(device_id, now, texts=self.texts, zone=zone)
        except (OSError, sqlite3.Error, ValueError):
            return []

    def stop(self, device_id: str, zone, now: float) -> List[dict]:
        """A pause or the app closing: every open conversation is handed over now, and the next look starts afresh."""
        if self.since is None:
            return []
        self.since = None
        try:
            inbox = self.inbox()
            return inbox.take_closed(device_id, now, texts=self.texts, zone=zone, flush=True) if inbox else []
        except (OSError, sqlite3.Error, ValueError):
            return []

    def waiting(self) -> int:
        try:
            inbox = self.inbox()
            return inbox.waiting() if inbox is not None and self.since is not None else 0
        except (OSError, sqlite3.Error):
            return 0
