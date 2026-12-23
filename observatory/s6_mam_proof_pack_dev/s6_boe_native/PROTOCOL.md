# DEV #377: transfer to independently written BOE notices

Fixed sources: eight BOE notices discoverable by error-correction wording,
14 operative locations in their official XML, not an exhaustive or randomized
sample. Freeze XML SHA-256, golden locators and both drivers before replay.
Gold encodes the exact new inline quotation, its full replacement paragraph
after an explicit heading, or the combination of operative paragraph and
replacement block for a structural replacement. Deletion without a block is
a single operative paragraph. No document text, name semantics or gold labels
are supplied to the selectors beyond the same XML input. Score exact body
child and inline range, at one citation bundle per operative location and at
most 680 UTF-8 bytes of excerpt text including newline separators (locator
metadata excluded) for both arms. One bundle can contain two adjacent body
children. Compare a local-marker-only baseline (inline pairing and heading + next
unit) with a type-aware neighboring-block checker. Count wrong selected spans,
misses, misses that cannot fit the fixed cap, and exact old-text leakage.
Reversing file processing order must not affect output. This is span
discovery in one publisher's XML, not checking current legal effect, actual
answers, MAM in production, or S6. Do not copy entire documents into Git.
