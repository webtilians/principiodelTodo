"""Immutable source spans and a separate durable retraction ledger."""
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Claim:
    key: str
    source: str
    start: int
    end: int
    status: str = "active"
    derived_from: tuple = ()
    related: tuple = ()


class Ledger:
    def __init__(self, claims, retired=()):
        self.index = {}
        for c in claims:
            if (not c.key or c.key in self.index or not 0 <= c.start < c.end
                    or c.status not in {"active", "superseded", "unverified", "retracted"}):
                raise ValueError("invalid claim")
            self.index[c.key] = c
        self.retired = set(retired)
        if not self.retired <= self.index.keys():
            raise ValueError("unknown tombstone")

    def retract(self, key):
        if key not in self.index:
            raise KeyError(key)
        self.retired.add(key)

    def visible(self):
        # Only proven dependencies propagate. Associations never revoke.
        live = set()
        while True:
            new = {k for k, c in self.index.items() if c.status == "active"
                   and k not in self.retired and set(c.derived_from) <= live}
            if new == live:
                return live
            live = new

    def snapshot(self):
        return json.dumps(sorted(self.retired))

    @classmethod
    def rebuild(cls, claims, snapshot):
        return cls(claims, json.loads(snapshot))
