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


def _process_writer(folder, key, statement, started, release, output, stop_before_write):
    """Test-only gate shared by two spawned processes on one local filesystem."""
    import os
    import sqlite3

    gate = sqlite3.connect(folder / "lab-writer-gate.db", timeout=0)
    try:
        try:
            gate.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            output.send(("busy", None))
            return

        def apply(memory):
            started.set()
            assert release.wait(10)
            if stop_before_write:
                os._exit(7)
            receipt = memory.remember(statement, kind="fact", project=PROJECT)
            match = re.fullmatch(r"Remembered as ([a-f0-9-]{36})\..*", receipt)
            assert match, receipt
            return match.group(1)

        rid = SealedMemories(Accounts(folder)).use(ACCOUNT, key, apply, writes=True)
        gate.commit()
        output.send(("saved", rid))
    finally:
        gate.close()
        output.close()


@pytest.mark.parametrize("stop_before_write", [False, True], ids=["commit", "process-exit"])
def test_local_sqlite_gate_serializes_sealed_writer_processes(tmp_path, stop_before_write):
    import multiprocessing
    import sqlite3

    pytest.importorskip("cryptography")
    accounts = Accounts(tmp_path)
    key, _ = accounts.create(ACCOUNT, "isolated temporary AMS fixture")
    # The fixture has one gate per account. No memory data goes into this DB.
    with sqlite3.connect(tmp_path / "lab-writer-gate.db") as gate:
        gate.execute("CREATE TABLE fixture (unused INTEGER)")
    gate.close()
    ctx = multiprocessing.get_context("spawn")
    receivers, processes, events = [], [], []

    def launch(statement, hold=False, stop=False):
        started, release = ctx.Event(), ctx.Event()
        events.extend((started, release))  # Keep named semaphores alive until each child exits.
        if not hold:
            release.set()
        reader, writer = ctx.Pipe(duplex=False)
        task = ctx.Process(target=_process_writer,
                           args=(tmp_path, key, statement, started, release, writer, stop))
        task.start()
        writer.close()
        processes.append(task)
        receivers.append(reader)
        return task, started, release, reader

    def outcome(task, receive):
        assert receive.poll(10)
        value = receive.recv()
        task.join(10)
        assert task.exitcode == 0
        return value

    try:
        first, active, release, first_out = launch(A, hold=True, stop=stop_before_write)
        assert active.wait(10)
        second, second_active, _, second_out = launch(B)
        assert outcome(second, second_out) == ("busy", None)
        assert not second_active.is_set()  # No read of an uncommitted starting image and no receipt.
        release.set()
        expected = set()
        if stop_before_write:
            first.join(10)
            assert first.exitcode == 7
            with pytest.raises(EOFError):
                first_out.recv()
        else:
            status, rid = outcome(first, first_out)
            assert status == "saved"
            expected.add(rid)
        retry, _, _, retry_out = launch(B)
        status, rid = outcome(retry, retry_out)
        assert status == "saved" and rid not in expected
        expected.add(rid)
        ids = SealedMemories(accounts).use(
            ACCOUNT, key, lambda memory: {row.id for row in memory.store.all()}, writes=False
        )
        assert ids == expected
    finally:
        for reader in receivers:
            reader.close()
        for task in processes:
            if task.is_alive():
                task.terminate()
            task.join(10)
            task.close()
