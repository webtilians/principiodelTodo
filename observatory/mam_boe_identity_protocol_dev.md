# DEV2-R: publication identity is not document-family identity
Frozen before implementation, Dec 17. Six real BOE publications: three instruments
and their three official corrections, each with a verified HTML, PDF and ELI URL.
Use the BOE HTML metadata as the trusted mapping between ID and ELI. Test every
unordered pair of the 18 URLs and run with both orders of the catalog. Report exact
relation (same publication, explicit correction relation, unrelated) and count
original/correction pairs incorrectly collapsed. Controls: distinct URLs, document
ID only (trusted catalog alias mapping for the ELI URL), flattened ELI family
(same base path, no corrigendum suffix), and two-level document+explicit reference.
The two-level arm must leave every distinct correction separable and link it only
once published; the three day-before/day-of controls must be exact. Do not equate
an ELI family with an independent witness, choose a legal interpretation, collapse
different versions/translations in general, or infer provenance for offline copies.
Only public links and metadata; not text extraction, retrieval efficacy or graph
superiority. Sources: https://www.boe.es/legislacion/eli.php and fixture URLs.
