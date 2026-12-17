"""R2-E.0. Offline provenance inventory only. Never feed these labels to a planner."""
import json
from pathlib import Path
import sys

COHORT = {"0003": (54, 8), "0054": (116, 0), "0059": (21, 3),
          "0067": (84, 30), "0069": (87, 0)}


def inventory(profile, dialogue):
    facts = {f["fact_id"]: f for f in profile["facts"]}
    requests = {q["request_text"]: q["target_fact_ids"] for q in dialogue["forget_requests"]}
    if len(requests) != len(dialogue["forget_requests"]):
        raise ValueError("ambiguous request text")
    prior = []
    for session in dialogue["sessions"]:
        for turn in session["turns"]:
            if turn["speaker"] != "user":
                continue
            if turn["text"] in requests:
                targets = set(requests[turn["text"]])
                if not targets:
                    raise ValueError("empty target")
                direct = [i for i, ids in enumerate(prior) if ids & targets]
                parents = {}
                for target in sorted(targets):
                    for parent in facts[target]["source_facts"]:
                        if parent not in facts:
                            raise ValueError("unknown source fact")
                        parents.setdefault(target, {})[parent] = [
                            i for i, ids in enumerate(prior) if parent in ids]
                return dict(instance=dialogue["instance_id"], prior=len(prior),
                            direct=direct, parents=parents)
            prior.append(set(turn["linked_fact_ids"]))
    raise ValueError("no verbatim request")


def read(path, key, wanted):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            name = row[key]
            if name in wanted:
                if name in rows:
                    raise ValueError("duplicate " + name)
                rows[name] = row
    if rows.keys() != wanted:
        raise ValueError("missing cohort rows")
    return rows


def main(root):
    names = {"profile-" + k for k in COHORT}
    profiles = read(root / "profiles.jsonl", "profile_id", names)
    dialogues = read(root / "dialogues.jsonl", "instance_id", {n + ":inst0" for n in names})
    for k, expected in COHORT.items():
        name = "profile-" + k
        result = inventory(profiles[name], dialogues[name + ":inst0"])
        if (result["prior"], len(result["direct"])) != expected:
            raise ValueError("R2-D denominator drift " + name)
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
