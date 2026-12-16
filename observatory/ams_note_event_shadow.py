"""Experimental, shadow-only admission of confirmed note deliveries."""
from dataclasses import dataclass

from observatory.ams_original_bindings import Original, OriginalBindings, Scope


def bound_note(scope: Scope, event_key: str) -> Original:
    """Caller attests the qualified key was minted by a trusted device boundary.

    One delivery is one provisional original, not proof of an independent
    observation or of the same upstream note across sign-ins. Do not feed a
    client event_id or a cached 'saved' response alone into this function.
    """
    if len(event_key) != 32 or any(ch not in "0123456789abcdef" for ch in event_key):
        raise ValueError("expected a complete server-side event key")
    identity = f"device-note-event:{event_key}"
    return Original(scope, identity, identity)


@dataclass(frozen=True)
class Admission:
    status: str
    original: Original | None = None


def admit_note(store: OriginalBindings, scope: Scope, event_key: str, original_bytes: bytes) -> Admission:
    """Only for a locally verified envelope on the current lab image, never cached or restored receipts."""
    original = bound_note(scope, event_key)
    status = store.admit(original, original_bytes, pin_event_scope=True)
    return Admission(status, None if status == "unavailable" else original)


def capture(store: OriginalBindings, scope: Scope, event_key: str, original_bytes: bytes) -> Original | None:
    return admit_note(store, scope, event_key, original_bytes).original
