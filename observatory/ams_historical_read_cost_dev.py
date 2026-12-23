"""DEV only: matched-result local latency of historical verification."""
from hashlib import sha256
from statistics import median
from time import perf_counter_ns

from observatory.ams_original_bindings import (
    Original, OriginalBindings, Scope, VerifiedImageLineage, review_restored, review_restored_batch,
)


def measure(compact: bool, population: int, repeats: int = 7):
    scope = Scope("lab", "historical-notes")
    key = b"AMS timing fixture only"
    originals = tuple(Original(scope, f"revision-{i}", f"note-{i}") for i in range(population))
    live = OriginalBindings(key, compact=compact)
    history = None
    try:
        for i, original in enumerate(originals):
            assert live.bind(original, sha256(f"fixture-{i}".encode()).digest() * 8)
        prior = live.snapshot()
        assert live.forget_note(originals[0])
        current = live.snapshot()
        history = OriginalBindings.open_backup(key, prior)
        lineage = VerifiedImageLineage(scope, 1, 2, sha256(prior).digest(), sha256(current).digest())
        for size in (1, 32, 128):
            request = originals[:size]
            allowed = frozenset(request)
            def separate():
                return tuple(review_restored(history, o, allowed=allowed, current=live, lineage=lineage)
                             for o in request)
            def batch():
                return review_restored_batch(history, request, allowed=allowed, current=live, lineage=lineage)

            expected = separate()
            assert expected[0].status == "forgotten"
            assert all(item.status == "restored_only" and len(item.content) == 256 for item in expected[1:])
            assert batch() == expected
            results = {"separate": [], "batch": []}
            arms = (("separate", separate), ("batch", batch))
            for i in range(repeats):
                for name, run in (arms if i % 2 == 0 else arms[::-1]):
                    begin = perf_counter_ns()
                    read = run()
                    results[name].append((perf_counter_ns() - begin) / 1e6)
                    assert read == expected
            yield ("compact" if compact else "full", population, len(current), size,
                   round(median(results["separate"]), 3), round(median(results["batch"]), 3))
    finally:
        if history is not None:
            history.close()
        live.close()


if __name__ == "__main__":
    print("layout population image_bytes requests separate_ms batch_ms")
    for compact in (False, True):
        for population in (256, 4096):
            for result in measure(compact, population):
                print(*result)
