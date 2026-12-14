"""Authored controls for wiring, not a held-out evaluation."""
TARGET = "1c8205d1-ec19-4ce8-84cf-c83431051629"
CLOCK = "2026-09-18T10:00:00Z"
TEXT = (
    "Acta definitiva. Se retira la decisión " + TARGET +
    ". En su lugar se usará la puerta de carga desde " + CLOCK + "."
)
CLAIM = {
    "action": "replace", "value": "puerta de carga", "target": TARGET,
    "effective": CLOCK,
    "evidence": {
        "intent": "Acta definitiva",
        "action": "Se retira la decisión " + TARGET + ". En su lugar se usará la puerta de carga",
        "value": "puerta de carga", "target": TARGET, "time": CLOCK,
    },
}
FIELDS = ("replace", "puerta de carga", TARGET, "2026-09-18T10:00:00+00:00")
APPROVE = {key: "supported" for key in ("intent", "action", "value", "target", "time")}
RULE_TEXT = "Vigente desde 2026-09-18T10:00Z: sur"
RULE_FIELDS = ("assert", "sur", None, "2026-09-18T10:00:00+00:00")
