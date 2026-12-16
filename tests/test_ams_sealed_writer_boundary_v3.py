"""AMS DEV: durability boundary of two local memory-service instances.

Only generated temp accounts and statements are used. The order of whole
replacements is controlled, so no simultaneous writes to a temp file.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import pytest

from src.infinito3.remote import SealedMemories
from src.infinito3.remote_accounts import Accounts

ACCOUNT = "ams-fixture"
PROJECT = "Proyecto Boreal"
A = "La caja naranja está en la balda superior."
B = "La bomba del circuito de prueba está apagada."


@pytest.mark.parametrize("layout", ["shared-instance", "independent", "externally-serialized"])
def test_sealed_writer_instance_boundary(tmp_path, layout):
    pytest.importorskip("cryptography")
    accounts = Accounts(tmp_path)
    key, _ = accounts.create(ACCOUNT, "isolated temporary AMS fixture")
    one = SealedMemories(accounts)
    two = one if layout == "shared-instance" else SealedMemories(Accounts(tmp_path))
    first_entered, second_requested, second_entered, first_committed = (Event() for _ in range(4))
    transaction_lock = Lock()

    def change(instance, statement, *, first):
        def remember(memory):
            if first:
                first_entered.set()
                assert second_requested.wait(5)
                if layout == "independent":
                    # The other action has already opened its own memory image.
                    assert second_entered.wait(5)
            else:
                second_entered.set()
                if layout == "independent":
                    # Independently loaded, but replacements are deliberately ordered.
                    assert first_committed.wait(5)
            return memory.remember(statement, kind="fact", project=PROJECT)

        def commit():
            receipt = instance.use(ACCOUNT, key, remember, writes=True)
            if first:
                first_committed.set()
            found = re.fullmatch(r"Remembered as ([a-f0-9-]{36})\..*", receipt)
            assert found, receipt
            return found.group(1)

        if not first:
            second_requested.set()
        if layout == "externally-serialized":
            with transaction_lock:
                return commit()
        return commit()

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(change, one, A, first=True)
        assert first_entered.wait(5)
        b = pool.submit(change, two, B, first=False)
        id_a, id_b = a.result(timeout=10), b.result(timeout=10)
        assert id_a != id_b

    ids = SealedMemories(accounts).use(
        ACCOUNT, key, lambda memory: {row.id for row in memory.store.all()}, writes=False
    )
    # Diagnostic controls, NOT a desirable multi-writer contract. The two
    # positive receipts from distinct instances don't guarantee durable A.
    assert ids == ({id_b} if layout == "independent" else {id_a, id_b})
