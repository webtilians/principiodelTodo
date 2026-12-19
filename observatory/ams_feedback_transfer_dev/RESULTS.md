# DEV AMS: learned source reputation fails when its role changes
Workshop training scored panel 72/72 useful, chat 16/72 and mirror 24/72. Each evaluation cohort contains three task structures × eight layout variants, 72 tasks; this is not 72 independent environments. Bytes include stored metadata; same 80% cap in every limited arm. Below, completed tasks and missed useful facts:

| Arm | Stage: complete | Stage: missed | Dispatch: complete | Dispatch: missed |
|---|---:|---:|---:|---:|
| Save all, uncapped | 72 | 0 | 72 | 0 |
| Recency | 46 | 23 | 48 | 22 |
| RuleBasedMemoryGate importance then recency | 46 | 23 | 58 | 12 |
| Learned source priority | 59 | 13 | 15 | 48 |
| Learned within each three-record recency band | 55 | 17 | 39 | 28 |

Unbounded learned source displaced 43 cases completed by the static score in dispatch. Even the bounded arm lost 20 such cases there and three in stage. At 60% dispatch: learned 0, bounded 17, recency 24, score 30. Both learned arms fail the frozen gate. Do not treat source name or historical reputation as a portable write-time retention score. A different experiment would be needed for measured authority scoped to stable provenance and action; this test does not disprove it. Domains, wording and source roles differ together; this does not isolate a causal effect of a role label. Synthetic, actual annotated admissions into temporary MCP stores, byte-equal retention replay with exact target IDs, no semantic read or live writing/deletion/deployment. Software gate is the actual importance score used as ranking in the simulator, not the current annotated admission veto. Reproduce in a checkout with the project installed: sha256sum -c frozen.sha256; python experiment.py > result.json; sha256sum -c replay.sha256.
