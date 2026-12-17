# AMS DEV: infer candidate pair without supplied topic links, frozen Dec 17
Keep the same Rust and PostgreSQL test fixtures, E5 top five, same wire bytes,
same additive language trigger, caps 355/525, and 8 orders. Compare baseline,
supplied topics, exact same verified source URL if precisely two entries in the
corpus share it, and reciprocal top cosine neighbour (passage embeddings,
fixed minimum .80, no parameter adjustment, no extra search). Test source
grouping with a simulated generic provenance label for all documents, with and
without the two-entry check; this corrupts matching metadata only and never
alters citation payload or scoring. Output exact quality, complete and changed
packets, relative evidence gains/losses, and corpus-level discovered pair
precision versus pre-existing topics. A pair is a packaging hint, not proof of
provenance or independent witnesses. Production remains unchanged.
