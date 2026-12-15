"""What the app keeps besides its session, in plain JSON in its folder because none of it is secret: its settings, what
each check last said and the day each was last notified, its device id (src/infinito3/remote_device_api.py), and since
phase 4 which sensors are on, the projects' rules and the last episodes sent, as the server wrote them, since phase
5 whether the PC is lent to INFINITO when unused, and in which hours, and since phase 6 which apps' notifications are
collected. Of a notifications episode it keeps only who and how many: what the notifications said is never here."""
import json
import uuid
from pathlib import Path

FILE = "state.json"
DEFAULTS = {
    "paused": False,
    "start_with_windows": False,
    "seen": {},
    "told": {},
    # The quick capture (phase 2): Ctrl+Alt and this letter (P-4), and the projects the person picks from. The app
    # cannot read the memory, so the list is the person's, kept here.
    "hotkey": "I",
    "projects": [],
    "last_sent": "Nada todavía.",
    # The passive sensors (phase 4), each off until the person switches it on; the rules of the projects sensor; until
    # when nothing is recorded («No registrar durante una hora»); and the last episodes sent, with whether the person
    # marked each as useful, for the gate of each sensor.
    "sensors": {"activity": False, "projects": False, "resources": False, "notifications": False, "chats": False},
    "project_rules": [],
    "quiet_until": 0,
    "episodes": [],
    "dropped": 0,
    # The notifications sensor (phase 6): the apps the person ticked or unticked, by name (an app not here is
    # collected if it is one of messages, mail or calendar), whether their texts go too, and how many were dropped on
    # the PC for looking like a code or a secret.
    "notification_apps": {},
    "notification_text": True,
    "notification_filtered": 0,
    # The chats sensor (OC-02): whether what the messages say goes too. Off until the person chooses it.
    "chat_text": False,
    # Lending the PC to a local model while it is unused (phase 5, part A of M3; planner.py): off until the person
    # switches it on, never on battery, and in these hours [from, until) or None for any hour (decision P-9).
    "lend": False,
    "lend_hours": None,
}


class State:
    def __init__(self, folder: Path):
        self.path = Path(folder) / FILE
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = {}
        self.data = {**json.loads(json.dumps(DEFAULTS)), **(loaded if isinstance(loaded, dict) else {})}
        if not self.data.get("device_id"):
            self.data["device_id"] = str(uuid.uuid4())
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        temporary.replace(self.path)

    def __getitem__(self, name):
        return self.data[name]

    def __setitem__(self, name, value) -> None:
        self.data[name] = value
        self.save()
