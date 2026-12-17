# MAM-S1.12 | Semantic scope

Frozen before implementation. Parent 3246a08 from #381, merged into the
S1.10 research branch. Synthetic only, no deployment, production writes
or benchmark cases. Test whether markers refer to the current claim.

## Gates

1. Reconstruct the 870 archived S1.11 decisions from pinned hashes and
   request logs, including all earlier gates. Require 870/870. Lock the
   reader, fixtures, tests, labels and manifest by commit before inference.
2. Repeat all 870 checks live with fresh extraction, same keys, labels,
   prompts, model and scoring. Veto every regression. Preserve exact spans,
   provenance, asides, pending alternatives, simulated withdrawals and
   five rebuilds. No invalid decisions, missed withdrawals or damage.
3. Separately run the two previously excluded Spanish formulations in
   their full original dispute histories (16 states). Use these exact
   messages with no punctuation added or text rewriting at input.
   - En el folleto el picnic es en Peña Alta y no sé cuál vale
   - La web insiste en Sala Vela pero sigue sin resolver
   Require literal candidate offsets from the original message on both
   disputed turns, plus the same journal assertions as S1.11.
4. Add 12 new eight-turn histories, six Spanish and six English. Each
   includes an implicit competing report, an unrelated confirmation
   alongside a repeated claim, indirect resolution, mixed polarity,
   and a second unrelated confirmation while a link is active. Require
   96/96 and 12/12 whole histories. Check both source turns in disputes,
   pending until settlement, immediate resolution with literal proof,
   no target from a negated clause. Report phase, language, vetoes and
   key-level failures separately. Do not pool the restored cases as new.
5. Before live calls, force adversarial signals for competing reports,
   misplaced confirmation, negation, and a valid implicit replacement.
   Never condition transitions on cases, labels or future turns.
6. Run gpt-5.6-luna once at temperature zero, reasoning none, two workers
   per panel, 768 extraction and 256 decision output tokens. At most
   1074 calls (336 structured, 92 extractions, 646 decision states).
   Archive raw answers, request hashes, traces, tokens and elapsed time.
   No retries, rescoring or tuning. Replay offline. Transport failure
   means incomplete. Any failed gate blocks promotion. Passing supports
   further independent validation only.
