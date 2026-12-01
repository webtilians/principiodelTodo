"""Independent packet auditor: standard library only, no retriever/generator imports.

Input must be the evaluator's original-source inventory, not an inventory emitted
by the retriever itself. This checks packets, not extraction quality or durable
backup deletion. Gold evidence sets never leave this evaluator.
"""
from datetime import date
import math


def audit_packet(packet, sources, *, account, spaces, at, budget,
                 forgotten=(), evidence_sets=()):
    findings = []
    ids = packet['ids']
    removed = set(forgotten)
    if len(set(ids)) != len(ids):
        findings.append('duplicate_id')
    if any(key not in sources for key in ids):
        findings.append('unknown_id')
    if removed.intersection(ids):
        findings.append('deleted_source')
    valid = set()
    for key in ids:
        source = sources.get(key)
        if source is None:
            continue
        if not account or source['account'] != account or source['space'] not in spaces:
            findings.append('unauthorized_source')
            continue
        since = date.fromisoformat(source['day'])
        until = date.fromisoformat(source['valid_until']) if source.get('valid_until') else None
        if since > at or (until is not None and at >= until):
            findings.append('invalid_time')
            continue
        if source.get('kind', 'original') != 'original':
            findings.append('derived_in_original_packet')
            continue
        if key not in removed:
            valid.add(key)
    if all(key in sources for key in ids):
        ordered = sorted(ids, key=lambda key: (sources[key]['day'], key))
        if ids != ordered:
            findings.append('noncanonical_order')
        text = '\n'.join(f"[{key}] ({sources[key]['day']}) [{sources[key]['origin']}] {sources[key]['text']}"
                         for key in ids)
        if packet['text'] != text:
            findings.append('source_text_mismatch')
    actual_tokens = math.ceil(len(packet['text']) / 4)
    if packet['tokens'] != actual_tokens:
        findings.append('wrong_token_count')
    if actual_tokens > budget:
        findings.append('over_budget')
    for support in evidence_sets:
        if not support or not set(support) <= set(sources):
            raise ValueError('invalid evaluator gold')
    complete = any(set(support) <= valid for support in evidence_sets)
    # Corrupted/unauthorized packets must never score as successful evidence.
    return {'ok': not findings, 'findings': sorted(set(findings)),
            'evidence_complete': bool(complete and not findings)}
