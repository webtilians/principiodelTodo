"""Experimental scoped claim ledger. No production storage."""
from dataclasses import dataclass, asdict
import json


@dataclass(frozen=True)
class Claim:
    key: str
    source: str
    text: str
    # Disjunction of conjunctions. Empty outer tuple denotes direct evidence.
    support: tuple = ()
    related: tuple = ()
    unresolved: bool = False


class Ledger:
    def __init__(self, scope):
        self.scope = scope
        self.claims = {}
        self.retired = set()

    def add(self, scope, claim):
        if scope != self.scope or claim.key in self.claims or not claim.key:
            raise ValueError("scope or identity conflict")
        if not claim.source or not claim.text or any(not group for group in claim.support):
            raise ValueError("missing evidence")
        self.claims[claim.key] = claim

    def seal(self):
        for c in self.claims.values():
            refs = set(c.related).union(*c.support)
            if not refs <= self.claims.keys():
                raise ValueError("foreign or missing reference")

    def retract(self, key):
        if key not in self.claims:
            raise KeyError(key)
        self.retired.add(key)

    def forget_fact(self, key, mentions):
        # Caller supplies reviewed, fact-specific mention IDs, never entire documents.
        ids = {key, *mentions}
        if not ids <= self.claims.keys():
            raise KeyError("missing mention")
        self.retired.update(ids)

    def correct(self, key, replacement):
        if key not in self.claims:
            raise KeyError(key)
        self.add(self.scope, replacement)
        try:
            self.seal()
        except ValueError:
            del self.claims[replacement.key]
            raise
        self.retract(key)

    def visible(self):
        self.seal()
        live = set()
        while True:
            new = {k for k, c in self.claims.items() if k not in self.retired
                   and (not c.support or any(set(group) <= live for group in c.support))}
            if new == live:
                return live
            live = new

    def pending(self):
        return {k for k in self.visible() if self.claims[k].unresolved}

    def snapshot(self):
        return json.dumps([self.scope, [asdict(c) for c in self.claims.values()],
                           sorted(self.retired)], sort_keys=True)

    @classmethod
    def restore(cls, snapshot):
        scope, rows, retired = json.loads(snapshot)
        result = cls(scope)
        for row in reversed(rows):
            row["support"] = tuple(tuple(g) for g in row["support"])
            row["related"] = tuple(row["related"])
            result.add(scope, Claim(**row))
        result.seal()
        for key in retired:
            result.retract(key)
        return result
