"""DEV only: portable export, not a replacement for the authoritative store.

Run with four pinned files: base112 head112 base113 head113.
"""
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import zlib

MAGIC = b"AMSX\x01"
U32 = struct.Struct(">I")
LIMIT = 16 * 1024 * 1024


def diff(old, new):
    prefix = 0
    while prefix < min(len(old), len(new)) and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(old), len(new)) - prefix and old[-suffix-1] == new[-suffix-1]:
        suffix += 1
    return prefix, suffix, new[prefix:len(new)-suffix]


def encode(rows, delta=False):
    packed = [MAGIC, U32.pack(len(rows))]
    seen = {}
    deltas = 0
    for key, prev, body in rows:
        if key in seen:
            raise ValueError("duplicate record id")
        def frame(obj):
            return zlib.compress(json.dumps(obj, ensure_ascii=False,
                                            separators=(",", ":")).encode())
        blob = frame([key, prev, body])
        if delta and prev in seen:
            candidate = frame([key, prev, *diff(seen[prev], body)])
            if len(candidate) < len(blob):
                blob = candidate
                deltas += 1
        packed.extend([U32.pack(len(blob)), blob])
        seen[key] = body
    return b"".join(packed), deltas


def decode(data):
    cursor = 0
    def take(size):
        nonlocal cursor
        if size > len(data) - cursor:
            raise ValueError("short archive")
        out = data[cursor:cursor+size]
        cursor += size
        return out
    if take(len(MAGIC)) != MAGIC:
        raise ValueError("unsupported format")
    (count,) = U32.unpack(take(U32.size))
    seen = {}
    result = []
    for _ in range(count):
        (size,) = U32.unpack(take(U32.size))
        decoder = zlib.decompressobj()
        obj = decoder.decompress(take(size), LIMIT)
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("invalid or oversized record")
        row = json.loads(obj)
        if not isinstance(row, list) or len(row) not in (3, 5):
            raise ValueError("invalid record")
        key, prev = row[:2]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("invalid or duplicate id")
        if prev is not None and not isinstance(prev, str):
            raise ValueError("invalid predecessor id")
        if len(row) == 3:
            body = row[2]
            if not isinstance(body, str):
                raise ValueError("invalid body")
        else:
            if prev not in seen:
                raise ValueError("missing delta base")
            old = seen[prev]
            prefix, suffix, middle = row[2:]
            if (type(prefix) is not int or type(suffix) is not int or
                    min(prefix, suffix) < 0 or prefix + suffix > len(old) or
                    not isinstance(middle, str)):
                raise ValueError("invalid delta")
            body = old[:prefix] + middle + old[len(old)-suffix:]
            if len(body.encode()) > LIMIT:
                raise ValueError("oversized reconstructed record")
        result.append((key, prev, body))
        seen[key] = body
    if cursor != len(data):
        raise ValueError("trailing bytes")
    return result


def publish(dest, data, expected, fault=None):
    """Same-directory temp; old+temp byte count, not allocated disk blocks."""
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as fp:
            tmp = Path(fp.name)
            fp.write(data[:-3] if fault == "short" else data)
            fp.flush()
            os.fsync(fp.fileno())
        peak = tmp.stat().st_size + (dest.stat().st_size if dest.exists() else 0)
        if decode(tmp.read_bytes()) != expected:
            raise ValueError("unexpected records")
        if fault == "pre-replace":
            raise OSError("injected abort before replace")
        os.replace(tmp, dest)
        return peak
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    # No power-loss guarantee: the directory is not synced in this prototype.


def rejects(fn):
    try:
        fn()
    except (ValueError, OSError, zlib.error):
        return
    raise AssertionError("invalid archive accepted")


def main():
    bodies = [Path(p).read_bytes().decode("utf-8") for p in sys.argv[1:]]
    assert len(bodies) == 4
    rows = [("112@1", None, bodies[0]), ("112@2", "112@1", bodies[1]),
            ("113@1", None, bodies[2]), ("113@2", "113@1", bodies[3]),
            ("short@1", None, "¿Vienes? 🚲"),
            ("short@2", "short@1", "¿Vienes hoy? 🚲")]
    plain, _ = encode(rows)
    compact, n = encode(rows, True)
    assert n >= 1 and decode(plain) == decode(compact) == rows
    with tempfile.TemporaryDirectory() as d:
        dest = Path(d) / "archive.amsx"
        publish(dest, plain, rows)
        for bad in ("short", "pre-replace"):
            rejects(lambda: publish(dest, compact, rows, bad))
            assert dest.read_bytes() == plain and len(list(Path(d).iterdir())) == 1
        peak = publish(dest, compact, rows)
        assert decode(dest.read_bytes()) == rows and peak == len(plain) + len(compact)
    rejects(lambda: decode(compact + b"\0"))
    rejects(lambda: decode(b"BAD!!" + compact[len(MAGIC):]))
    # Wrong compressed bytes and missing required predecessor.
    bad = bytearray(compact)
    bad[-1] ^= 1
    rejects(lambda: decode(bytes(bad)))
    frame = zlib.compress(b'["new","missing",0,0,"text"]')
    rejects(lambda: decode(MAGIC + U32.pack(1) + U32.pack(len(frame)) + frame))
    # Drop historical row by building a fresh export from exact decoded bodies.
    remaining = [row for row in rows if row[0] != "112@1"]
    retired, n2 = encode(remaining, True)
    assert decode(retired) == remaining
    retired_plain, _ = encode(remaining)
    assert decode(retired_plain) == remaining
    assert [Path(p).read_bytes().decode("utf-8") for p in sys.argv[1:]] == bodies
    print(json.dumps(dict(plain=len(plain), compact=len(compact), deltas=n,
                          replace_peak=peak, retired=len(retired), retired_deltas=n2,
                          retire_peak=len(compact)+len(retired),
                          retire_peak_plain=len(plain)+len(retired_plain), rejected=6,
                          records=len(rows))))


if __name__ == "__main__":
    main()
