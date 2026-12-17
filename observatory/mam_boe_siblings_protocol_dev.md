# DEV2: correcting a different field does not replace the earlier correction

Extend the previously used three BOE science hiring dossiers with later public
documents: arrivals on 9/10 November clarify places versus destinations, and
the March notice establishes a different procedural deadline. Sources are the
official XML records at https://www.boe.es/diario_boe/xml.php?id={id}; store
only metadata, relevant original references and paraphrased evidence. Freeze
bank and gold before running. Dates are start of publication day, not effective
legal state. Test with 19 fixed queries, two insertion orders, maximum one
verbatim evidence row plus its document ID (same bound at each arm).
All controls know the target dossier, except the index derives that dossier
from direct official XML references, including the distinct 420 link. Compare
scoped SQLite hybrid (HashEmbedding128, top one), latest publication in scope
and same eligibility with manually assigned field and sub-scope. No fitting
against questions. Only a source-selection test: neither natural-language
field extraction, calendar arithmetic, interpretation of law, nor graph
superiority. Pass the typed selector only if it never takes another field or
future document and recovers every eligible pre-labelled reference.
