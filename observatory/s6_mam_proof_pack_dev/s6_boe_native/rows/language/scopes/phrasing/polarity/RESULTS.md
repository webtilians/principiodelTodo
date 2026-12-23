# DEV #377: apply explicit exclusion before selecting a row

The terminal-exclusion treatment improved from 8/18 to 16/18 exact outcomes
on new queries at the same 680-byte ceiling. Wrong citations fell 5→1, and
missed valid rows fell 5→1. Earlier phrasing cases improved from 19/24 to
22/24 with no wrong citations; the 68 other inherited cases were unchanged.
Case-order reversal did not change results.

Do not promote: we still wrongly cited the expressly excluded Secretariat in
a query that put the exclusion first and asked for “another post” later. A
reversal framed as “before / now” still led to abstention on a valid request.
The gain is local to terminal, typed exclusions. A safe next comparison
should bind each exclusion to the right clause and preserve the affirmed
entity across the reversal, rather than adding unrelated keywords.

Run `sha256sum -c frozen.sha256 && python audit.py` after fetching both parent
sources. This is diagnostic only, not a change to the original 31/32,
production MAM, deployment, or a new protected-bank result.
