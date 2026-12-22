# B100 R2-I | Synthetic response audit

[Protocol frozen before inference](https://github.com/webtilians/principiodelTodo/blob/b012f06fe6d4df02cd477f065038a730dccb9a3b/docs/B100_R2I_PROTOCOL.md)
· [Preflight](https://github.com/webtilians/principiodelTodo/actions/runs/49898269999)
· [Both model jobs](https://github.com/webtilians/principiodelTodo/actions/runs/49898368589)

The 168 unique prompts and metadata matched across both runs and freeze:
`7dd03eb54d1461c89affda53ea82515eaeca6d763d2204df8d74065dd6423af7`.
Each of 12 items appears in both orders under seven mappings.

## Frozen verdict: reject both interfaces

FLAN-T5-base picked the meaning "both" 168/168 times. Letter counts A/B/C/D
were 48/48/24/48 and displayed line counts were 24/24/96/24. This rules
out a constant letter or position on this suite. It cannot distinguish
preference for the word "both" from semantic reasoning. Correct 42/168,
3/12 perfect, 12/12 stable. Mean correct-minus-best-alternative logit
was -1.062. Retire this interface from DEV.

Luna returned zero single-letter answers. The strict parser classified
all 168 invalid. The prompt asked for one answer but did not require a
bare letter, whereas FLAN was constrained to letters by scoring. This is
a format confound. A zero score cannot be interpreted as zero understanding.

## Exploratory only, same saved responses

[Format inspection](https://github.com/webtilians/principiodelTodo/actions/runs/49898807202)
· [Exact-option diagnostic](https://github.com/webtilians/principiodelTodo/actions/runs/49898902607).
After seeing the format, match each entire stripped answer to one complete
option printed for that prompt. No fuzzy matching or additional model calls.
168 matched, 155/168 correct (92.3%), 8/12 stable and 8/12 perfect. Luna
selected first/second/both/neither 34/37/54/43 times. No Luna logits.
This diagnostic cannot replace the frozen score and also misses the
all-correct criterion. The 168 prompts are dependent variations of 12 items.

Before further DEV work, freeze a compatible response contract and test
new synthetic items. No production, DEV or Luna 20/40 run here.
