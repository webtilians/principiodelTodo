# DEV2: link evidence straight from BOE XML

Check whether the XML published by BOE can replace human curation of the document
identity, publication date and **document-level** correction link for the six
already labelled documents in the phase experiment. This is a new ingestion
control, not an independent transfer bank. No change to production or CONFIRM.

Source per row: https://www.boe.es/diario_boe/xml.php?id=`{id}`
(fetched 2026-12-17). The tiny snapshots keep the original ID, signing and
publication fields and reference nodes; no titles or full texts. Source SHA256s
in the bank refer to the untrimmed XML. Official source format context:
https://www.boe.es/diario_boe/ayuda.php

Freeze: six releases, three known targets per direction, seven cutoffs and input
order/reverse order. Compare trusting the printed signing date and trusting the
post-publication backlinks of an already visible original with following only
matching correction-to-original reference nodes using the two actual publication
dates. Count exact edge sets and every future edge, including the same-day
boundary. Separate constructed negatives test missing/wrong ID or publication,
unknown relationship, only a backlink, no target and nonmatching dossiers.
Acceptance: exactly all three positive directed edges; exact snapshots at all
cutoffs in both orders; no future, unknown or ambiguous edges. Field-level
correction and triggering criterion remain unextracted. A current XML snapshot
cannot prove when its metadata was first indexed; this tests published-document
eligibility at day resolution only, not historical observability or legal effect.
