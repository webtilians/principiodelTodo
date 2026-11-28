"""A PC episode as an event of the INFINITO Device API v1 (src/infinito3/remote_device_api.py): observed, with its
own event_id, so the queue can send it again and the server keeps it once."""
import uuid
from datetime import datetime


def _moment(at: float, zone) -> str:
    moment = datetime.fromtimestamp(round(at))
    return (moment.astimezone(zone) if zone is not None else moment.astimezone()).isoformat()


def episode_event(capability: str, begin: float, end: float, payload: dict, device_id: str, zone=None) -> dict:
    return {"v": 1, "event_id": str(uuid.uuid4()), "device_id": device_id, "capability": capability, "type": "episode",
            "origin": "observed", "observed_from": _moment(begin, zone), "observed_to": _moment(end, zone),
            "payload": payload}
