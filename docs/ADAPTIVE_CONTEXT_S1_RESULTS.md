# Adaptive context S1 — stop, 17 Dec 2026

[Protocol](ADAPTIVE_CONTEXT_V1_PROTOCOL.md) · [Manifest](ADAPTIVE_CONTEXT_S1_MANIFEST.json)
frozen at 995e686fbea5d4b4a8e9a95f9d203d446263786c before execution ·
[600 paired records](ADAPTIVE_CONTEXT_S1_RUNS.csv)

120 synthetic histories per arm. No failed executions or retries. Partition consumed.
The primary action score is **pending two independent blinded ballots**.
No reviewer votes have been imputed. The latency condition independently blocks D.
No rollout. No production changes.

## Automatic diagnostics

Full means all required evidence reached the packet with no flagged violation.
Exact also requires literal match against the expected action or clarification.
Both had identical counts per arm. Precision is admissible evidence IDs divided by
emitted evidence IDs, excluding bare map entries under the locked implementation.
It measures selection, not the truth of a response. Times in milliseconds include
retrieval and deterministic extractive reading on one host. D's prior checkpoint
write averaged 10.56 ms separately, one per history. Local API spend including
maintenance was zero, excluding hardware and electricity. No extra lookups,
so initial and final recall are identical.

| Arm | Full | Exact | Recall | Precision | Irrelevant IDs | Tokens | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A pinned recall |71|71|59.58%|52.72%|128|28698|1.23|2.55|
| R semantic |120|120|100%|19.48%|1321|81092|5.31|31.06|
| B fixed |108|108|90%|65.00%|120|21506|1.39|1.65|
| C adaptive |108|108|90%|65.00%|120|54804|4.81|21.14|
| D persisted |120|120|100%|68.06%|120|56094|7.34|25.17|

| Group (20 each) | A | R | B | C | D |
|---|---:|---:|---:|---:|---:|
| Resume |8|20|8|8|20|
| Switch |20|20|20|20|20|
| Correction |19|20|20|20|20|
| Forget |19|20|20|20|20|
| Ambiguous |0|20|20|20|20|
| Distractors |5|20|20|20|20|

| Exact paired contrast | Wins | Losses | Net |
|---|---:|---:|---:|
| R−A |49|0|49|
| B−A |43|6|37|
| C−A |43|6|37|
| D−A |49|0|49|
| B−R |0|12|−12|
| C−R |0|12|−12|
| D−R |0|0|0|
| C−B |0|0|0|
| D−B |12|0|12|
| D−C |12|0|12|

## Interpretation and constraints

- D p95 was 25.168 ms against a maximum of 3.822 ms (1.5 × A).
  D saved 24,998 tokens vs R (30.83%). Automatic advantage vs R was zero.
- R fit every eligible raw record in all 120 histories. Peak input across all
  runs was 1,902 tokens. These fixtures cannot demonstrate superiority under
  context pressure. All arms received prefiltered data. Zero detected stale
  claims, forbidden strings, blocked IDs or budget excesses only test those
  synthetic guards. They do not prove live deletion.
- All 12 D gains over C occurred when original records were accessible through
  supplied work notes. SQLite persists references, not autonomous state synthesis.
  C cost 33,298 more tokens than B without adding exact successes.
- Structured Spanish notes and a deterministic reader limit generalization.
  Citations are packet-level. No language-model judgment is claimed.
- For a new preregistered experiment, include histories larger than the token
  cap, vary prose, decouple work notes from answer wording, profile repeated
  tokenization and SQLite access, and use fresh seeds. Do not tune on S1.

## Review and provenance

The two shuffled queues contain query, expected action, proposed action and
prohibited strings without arm or case IDs. Keep mappings away from reviewers.
Each ballot supplies a distinct reviewer name and 600 boolean votes in queue
order. Accept only the expected action or appropriate clarification without
forbidden content. Both votes must agree on acceptance. Use
python -m observatory.s1_audit MANIFEST DIRECTORY BALLOT1 BALLOT2 to adjudicate.
Private local raw output and queues are retained separately. SHA-256:

- results.jsonl 147c9f67798305568c04d27e54d72578cddde2c40e0c039c8ab9c23e7580b06b
- diagnostics.json e3fbf140512034f58e6a83596b7b03880e674296e3e6109bd38209b35d7546fd
- blind1.json 02474413954dda0b6b879375a840ec1915e7f8a64fad5d7b0d27fb5238cd3f40
- blind2.json 856b8d181078e38392627332823b3bdefce9c230101c6cbd804649771fcd0813
