import XCTest
import HealthKit
@testable import INFINITO

/// HealthKit as an append-only log per type: an anchor is a position in it.
@MainActor
private final class FakeSource: HealthChangeSource {
    enum Entry { case added(HealthSampleRow), deleted(String) }

    var available = true
    var authorized = 0
    var log: [String: [Entry]] = [:]
    var locked = false
    var slow: Set<String> = []
    var observed = 0
    var stopped = 0
    var queries = 0
    /// What one read costs, such as moving the clock on.
    var onRead: (() -> Void)?

    func authorize(_ types: [HealthTypeInfo]) async throws { authorized += 1 }

    func changes(_ type: HealthTypeInfo, anchor: Data?, limit: Int) async throws -> HealthChanges {
        if locked { throw HealthSyncError.locked }
        if slow.contains(type.identifier) { throw HealthSyncError.timedOut }
        queries += 1
        onRead?()
        let position = anchor.flatMap { Int(String(decoding: $0, as: UTF8.self)) } ?? 0
        let entries = Array((log[type.identifier] ?? []).dropFirst(position).prefix(limit))
        var rows: [HealthSampleRow] = []
        var deleted: [String] = []
        for entry in entries {
            switch entry {
            case .added(let row): rows.append(row)
            case .deleted(let uuid): deleted.append(uuid)
            }
        }
        return HealthChanges(rows: rows, deleted: deleted, anchor: Data(String(position + entries.count).utf8),
                             more: entries.count >= limit)
    }

    func observe(_ types: [HealthTypeInfo], onChange: @escaping (String, @escaping () -> Void) -> Void) {
        observed += 1
    }

    func stopObserving() { stopped += 1 }
}

@MainActor
private final class FakeTransport: HealthTransport {
    var events: [DeviceEvent] = []
    var refuse: Set<String> = []
    var off: String?
    var failSamplesAt: Int?
    var pendingDays: [Int] = []
    var adoptAnswer: [String: Int] = ["saved": 1, "adopted": 0, "known": 1]
    var adoptLater = false
    var badSamples: Set<String> = []
    var accepted: [String] = []

    var samples: [DeviceEvent] { events.filter { $0.type == "samples" } }

    func uuids(of type: String? = nil) -> [String] {
        samples.filter { type == nil || $0.payload["type"] == .string(type!) }.flatMap { event -> [String] in
            guard case .array(let rows)? = event.payload["samples"] else { return [] }
            return rows.compactMap { row in
                if case .array(let parts) = row, case .string(let uuid)? = parts.first { return uuid }
                return nil
            }
        }
    }

    func send(_ event: DeviceEvent) async -> Sender.Direct {
        events.append(event)
        if let off { return .off(off) }
        switch event.type {
        case "samples":
            if let at = failSamplesAt, samples.count == at {
                failSamplesAt = nil
                return .later
            }
            if case .string(let type)? = event.payload["type"], refuse.contains(type) {
                return .refused("a quantity's unit is a HealthKit unit")
            }
            guard case .array(let rows)? = event.payload["samples"] else { return .refused("no samples") }
            var uuids: [String] = []
            for (index, row) in rows.enumerated() {
                guard case .array(let parts) = row, case .string(let uuid)? = parts.first else { continue }
                if badSamples.contains(uuid) { return .refused("sample \(index): a sample's start and end are …") }
                uuids.append(uuid)
            }
            accepted += uuids
            return .ok(["saved": 1, "added": rows.count, "duplicates": 0])
        case "deleted":
            guard case .array(let items)? = event.payload["deleted"] else { return .refused("no items") }
            return .ok(["saved": 1, "deleted": items.count])
        case "synced":
            return .ok(["saved": 1, "summaries": 1, "pending_days": pendingDays.isEmpty ? 0 : pendingDays.removeFirst()])
        case "adopt":
            return adoptLater ? .later : .ok(adoptAnswer)
        default:
            return .ok(["saved": 1, "erased": 1, "forgotten": 2])
        }
    }
}

private final class Clock { var now = Date(timeIntervalSince1970: 1_797_069_600) }  // 12/12/2026

private final class Who { var session: (clientID: String, deviceID: String)? = ("c1", "d1") }

final class HealthSyncTests: XCTestCase {
    private let steps = HKQuantityTypeIdentifier.stepCount.rawValue
    private let pulse = HKQuantityTypeIdentifier.heartRate.rawValue

    private func row(_ start: Date, minutes: Double = 1, value: Double = 10, source: String = "Salud Huawei: Europa",
                     bundle: String = "com.huawei.health") -> HealthSampleRow {
        HealthSampleRow(id: UUID(), start: start, end: start.addingTimeInterval(minutes * 60), value: value, extras: [:],
                        source: HealthSourceInfo(name: source, bundle: bundle), device: nil, userEntered: false)
    }

    private func info(_ identifier: String) throws -> HealthTypeInfo {
        try XCTUnwrap(HealthCatalog.all.first { $0.identifier == identifier }, identifier)
    }

    @MainActor
    private func make(_ source: FakeSource, _ transport: FakeTransport, clock: Clock, who: Who,
                      build: String = "1", folder: URL? = nil) -> (HealthSync, URL) {
        let directory = folder ?? FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let defaults = UserDefaults(suiteName: "health-\(directory.lastPathComponent)")!
        let sync = HealthSync(source: source, transport: transport, file: HealthSyncFile(directory: directory),
                              defaults: defaults, session: { who.session }, build: build, clock: { clock.now })
        return (sync, directory)
    }

    func testASampleIsSentAsTheServerTakesIt() throws {
        let start = Date(timeIntervalSince1970: 1_797_069_600.7)
        let category = try XCTUnwrap(HealthWire.sample(row(start, value: 4), kind: .category))
        XCTAssertEqual(category.value, .int(4))
        XCTAssertEqual(category.start, 1_797_069_600)
        XCTAssertEqual(category.end, 1_797_069_660)
        XCTAssertEqual(HealthWire.sample(row(start, value: 61), kind: .discrete)?.value, .int(61))
        XCTAssertEqual(HealthWire.sample(row(start, value: 0.97 * 100), kind: .discrete)?.value, .int(97))
        XCTAssertEqual(HealthWire.sample(row(start, value: 36.6), kind: .discrete)?.value, .double(36.6))
        XCTAssertNil(HealthWire.sample(row(Date(timeIntervalSince1970: 900_000_000)), kind: .discrete))
        XCTAssertNil(HealthWire.sample(row(start, minutes: 8 * 1_440), kind: .category))
        XCTAssertNil(HealthWire.sample(row(start, value: .nan), kind: .discrete))
        XCTAssertNotNil(HealthWire.sample(row(start, minutes: 7 * 1_440), kind: .category))

        XCTAssertEqual(HealthWire.clean("Salud\u{00A0}Huawei:\nEuropa\u{200B}"), "Salud Huawei: Europa")
        XCTAssertEqual(HealthWire.clean(String(repeating: "x", count: 100)).unicodeScalars.count, 80)
        XCTAssertEqual(HealthWire.clean(" \u{200B} "), "?")
    }

    func testBatchesStayWithinWhatTheServerTakes() throws {
        let type = try info(steps)
        let start = Date(timeIntervalSince1970: 1_797_000_000)
        let samples = (0..<1_000).compactMap { index -> HealthWireSample? in
            let name = "Fuente \(index % 20) " + String(repeating: "n", count: 70)
            return HealthWire.sample(row(start.addingTimeInterval(Double(index) * 60), value: Double(index) + 0.25,
                                         source: name, bundle: "com.example.\(index % 20)." + String(repeating: "b", count: 50)),
                                     kind: .cumulative)
        }
        let batches = HealthWire.batches(type, samples, tz: "Europe/Madrid")
        XCTAssertEqual(batches.map(\.count).reduce(0, +), 1_000)
        var sent: [String] = []
        for batch in batches {
            guard case .array(let rows)? = batch.payload["samples"], case .array(let sources)? = batch.payload["sources"]
            else { return XCTFail("a batch without samples or sources") }
            XCTAssertLessThanOrEqual(rows.count, HealthWire.maxSamples)
            XCTAssertLessThanOrEqual(sources.count, HealthWire.maxSources)
            XCTAssertEqual(batch.payload["unit"], .string("count"))
            XCTAssertEqual(batch.payload["kind"], .string("cumulative"))
            let event = DeviceEvent.health("samples", payload: batch.payload, from: batch.from, to: batch.to)
            XCTAssertLessThanOrEqual(try JSONEncoder().encode(event).count, 16 * 1_024)
            for case .array(let parts) in rows { if case .string(let uuid)? = parts.first { sent.append(uuid) } }
        }
        XCTAssertEqual(sent, samples.map(\.uuid))

        let gone = (0..<1_000).map { _ in UUID().uuidString }
        let payloads = HealthWire.deletedPayloads(type, gone)
        XCTAssertEqual(payloads.count, 4)
        for payload in payloads {
            let event = DeviceEvent.health("deleted", payload: payload, from: start, to: start)
            XCTAssertLessThanOrEqual(try JSONEncoder().encode(event).count, 16 * 1_024)
        }
        guard case .array(let first)? = payloads[0]["deleted"], case .array(let item) = first[0] else {
            return XCTFail("deleted items are [uuid, null]")
        }
        XCTAssertEqual(item, [.string(gone[0]), .null])
    }

    @MainActor
    func testTheFirstTimeEverythingGoesAndOnlyThenTheDaysAreSummedUp() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let (sync, _) = make(source, transport, clock: clock, who: Who())
        source.log[steps] = (0..<2_500).map { .added(row(clock.now.addingTimeInterval(-Double($0 + 10) * 60))) }
        source.log[pulse] = (0..<10).map { .added(row(clock.now.addingTimeInterval(-Double($0 + 10) * 60), minutes: 0)) }
        transport.pendingDays = [2, 0]
        await sync.enable()
        XCTAssertEqual(source.authorized, 1)
        XCTAssertEqual(source.observed, 1)
        XCTAssertTrue(sync.enabled)
        XCTAssertEqual(Set(transport.uuids(of: steps)).count, 2_500)
        XCTAssertEqual(transport.uuids(of: pulse).count, 10)
        XCTAssertEqual(sync.sent, 2_510)
        XCTAssertEqual(sync.pendingTypes, 0)
        XCTAssertEqual(transport.events.filter { $0.type == "synced" }.count, 2)
        XCTAssertEqual(transport.events.last?.type, "synced")
        XCTAssertTrue(transport.events.allSatisfy { $0.capability == "phone.health" && $0.origin == "observed" })
        XCTAssertEqual(sync.status, "Al día.")
        // What the screen shows: the newest sample read, the last confirmation and the newest sample confirmed.
        XCTAssertEqual(sync.lastConfirmed, clock.now)
        let newest = clock.now.addingTimeInterval(-9 * 60)  // the newest step sample ends a minute after it starts
        XCTAssertEqual(sync.lastRead, newest)
        XCTAssertEqual(sync.lastStored, newest)

        // Nothing new: nothing is sent, not even a summary.
        let before = transport.events.count
        await sync.run(only: nil)
        XCTAssertEqual(transport.events.count, before)
        // A new sample: only it goes, then the summaries.
        source.log[pulse]?.append(.added(row(clock.now.addingTimeInterval(-120), minutes: 0)))
        await sync.run(only: [pulse])
        XCTAssertEqual(transport.events.count, before + 2)
        XCTAssertEqual(sync.sent, 2_511)
    }

    @MainActor
    func testACutKeepsTheAnchorSoNothingIsLost() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let (sync, _) = make(source, transport, clock: clock, who: Who())
        source.log[steps] = (0..<600).map { .added(row(clock.now.addingTimeInterval(-Double($0 + 10) * 60))) }
        transport.failSamplesAt = 2
        await sync.enable()
        XCTAssertTrue(sync.status?.hasPrefix("Sin conexión") == true)
        XCTAssertEqual(sync.sent, 0)  // the anchor did not move: the chunk goes again whole
        XCTAssertFalse(transport.events.contains { $0.type == "synced" })
        await sync.run(only: nil)
        XCTAssertEqual(Set(transport.uuids(of: steps)).count, 600)
        XCTAssertEqual(sync.sent, 600)
        XCTAssertEqual(transport.events.last?.type, "synced")
    }

    @MainActor
    func testARefusedTypeWaitsWithoutHoldingBackTheOthers() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let who = Who()
        let (sync, folder) = make(source, transport, clock: clock, who: who)
        source.log[steps] = [.added(row(clock.now.addingTimeInterval(-600)))]
        source.log[pulse] = [.added(row(clock.now.addingTimeInterval(-600), minutes: 0))]
        transport.refuse = [pulse]
        await sync.enable()
        XCTAssertEqual(sync.blocked[pulse], "a quantity's unit is a HealthKit unit")
        XCTAssertEqual(transport.uuids(of: steps).count, 1)
        XCTAssertEqual(sync.pendingTypes, 0)
        XCTAssertEqual(transport.events.last?.type, "synced")
        let refused = transport.samples.count
        await sync.run(only: nil)
        XCTAssertEqual(transport.samples.count, refused)  // not tried again the same day
        // A day later it is tried again by itself, without the person or a new version of the app.
        clock.now = clock.now.addingTimeInterval(HealthSync.retryBlocked)
        await sync.run(only: nil)
        XCTAssertEqual(transport.samples.count, refused + 1)
        XCTAssertNotNil(sync.blocked[pulse])
        // The next version of the app tries again.
        transport.refuse = []
        let (upgraded, _) = make(source, transport, clock: clock, who: who, build: "2", folder: folder)
        XCTAssertTrue(upgraded.enabled)
        await upgraded.run(only: nil)
        XCTAssertEqual(transport.uuids(of: pulse).count, 3)  // the first time, a day later, and this version
        XCTAssertEqual(transport.accepted.filter { Set(transport.uuids(of: pulse)).contains($0) }.count, 1)
        XCTAssertNil(upgraded.blocked[pulse])
    }

    @MainActor
    func testDeletionsGoAndASampleStillAheadWaitsUntilItHasHappened() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let (sync, _) = make(source, transport, clock: clock, who: Who())
        let past = row(clock.now.addingTimeInterval(-600))
        let ahead = row(clock.now.addingTimeInterval(-60), minutes: 120)
        let aheadToo = row(clock.now.addingTimeInterval(-60), minutes: 240)
        source.log[steps] = [.added(past), .added(ahead), .added(aheadToo)]
        await sync.enable()
        XCTAssertEqual(transport.uuids(of: steps), [past.id.uuidString])

        source.log[steps]?.append(.deleted(past.id.uuidString))
        source.log[steps]?.append(.deleted(aheadToo.id.uuidString))
        clock.now = clock.now.addingTimeInterval(3 * 3_600)
        await sync.run(only: nil)
        let deleted = transport.events.filter { $0.type == "deleted" }
        XCTAssertEqual(deleted.count, 1)
        XCTAssertEqual(deleted.first?.payload["deleted"],
                       .array([.array([.string(past.id.uuidString), .null]),
                               .array([.string(aheadToo.id.uuidString), .null])]))
        // The one still ahead went once it had happened; the deleted one never did.
        XCTAssertEqual(transport.uuids(of: steps), [past.id.uuidString, ahead.id.uuidString])
    }

    @MainActor
    func testWhenTheServerCannotGoOnANewSignInSendsEverythingAgainAndErasingForgetsItAll() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let who = Who()
        let (sync, _) = make(source, transport, clock: clock, who: who)
        source.log[steps] = (0..<5).map { .added(row(clock.now.addingTimeInterval(-Double($0 + 10) * 60))) }
        await sync.enable()
        XCTAssertEqual(transport.uuids(of: steps).count, 5)
        who.session = ("c2", "d2")  // a new sign-in is a new folder on the server, and this one cannot adopt
        await sync.run(only: nil)
        XCTAssertEqual(transport.events.filter { $0.type == "adopt" }.count, 1)
        XCTAssertEqual(transport.uuids(of: steps).count, 10)
        XCTAssertEqual(sync.sent, 5)

        let erased = await sync.erase()
        XCTAssertTrue(erased)
        XCTAssertEqual(transport.events.last?.type, "erase")
        XCTAssertFalse(sync.enabled)
        XCTAssertEqual(sync.sent, 0)
        XCTAssertTrue(sync.status?.contains("2 resúmenes") == true)
        let count = transport.events.count
        await sync.run(only: nil)
        XCTAssertEqual(transport.events.count, count)  // off: nothing more goes
    }

    @MainActor
    func testALockedIPhoneOrNoSignInSendsNothing() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let who = Who()
        let (sync, _) = make(source, transport, clock: clock, who: who)
        source.log[steps] = [.added(row(clock.now.addingTimeInterval(-600)))]
        source.locked = true
        await sync.enable()
        XCTAssertTrue(transport.events.isEmpty)
        XCTAssertTrue(sync.status?.hasPrefix("Esperando a que desbloquees") == true)
        // Unlocking the iPhone goes on by itself; a second unlock with nothing waiting does nothing.
        source.locked = false
        await sync.unlocked()
        XCTAssertEqual(transport.uuids(of: steps).count, 1)
        let afterUnlock = transport.events.count
        await sync.unlocked()
        XCTAssertEqual(transport.events.count, afterUnlock)
        transport.events = []
        source.log[steps]?.append(.added(row(clock.now.addingTimeInterval(-300))))
        who.session = nil
        await sync.run(only: nil)
        XCTAssertTrue(transport.events.isEmpty)
        sync.disable()
        XCTAssertEqual(source.stopped, 1)
        XCTAssertFalse(sync.enabled)
    }

    @MainActor
    func testSigningOutAndInAgainKeepsSendingWhereItWasWithoutAskingAgain() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let who = Who()
        let (sync, folder) = make(source, transport, clock: clock, who: who)
        source.log[steps] = (0..<5).map { .added(row(clock.now.addingTimeInterval(-Double($0 + 10) * 60))) }
        await sync.enable()
        XCTAssertEqual(source.authorized, 1)
        sync.signedOut()
        XCTAssertTrue(sync.enabled)  // signing out does not turn it off
        XCTAssertEqual(sync.sent, 5)
        who.session = nil
        await sync.run(only: nil)
        XCTAssertEqual(transport.uuids(of: steps).count, 5)  // nothing goes while signed out

        // Signed in again: the server goes on with the earlier sign-in's samples; only the new one goes.
        who.session = ("c2", "d2")
        transport.adoptAnswer = ["saved": 1, "adopted": 1, "known": 1, "samples": 5]
        source.log[steps]?.append(.added(row(clock.now.addingTimeInterval(-120))))
        let (again, _) = make(source, transport, clock: clock, who: who, folder: folder)  // after a restart too
        XCTAssertTrue(again.enabled)
        await again.run(only: nil)
        let adopt = try XCTUnwrap(transport.events.first { $0.type == "adopt" })
        XCTAssertEqual(adopt.payload, ["client": .string("c1"), "device": .string("d1")])
        XCTAssertEqual(transport.uuids(of: steps).count, 6)
        XCTAssertEqual(again.sent, 6)
        XCTAssertEqual(source.authorized, 1)  // never asked again
        await again.run(only: nil)
        XCTAssertEqual(transport.events.filter { $0.type == "adopt" }.count, 1)  // once

        // No answer from the server: nothing is reset or sent, and it asks again the next time.
        who.session = ("c3", "d3")
        transport.adoptLater = true
        let before = transport.events.count
        await again.run(only: nil)
        XCTAssertEqual(transport.events.count, before + 1)
        XCTAssertTrue(again.status?.hasPrefix("Sin conexión") == true)
        XCTAssertEqual(again.sent, 6)
        // Another memory (or this iPhone disconnected on the Apps page): Apple Health does not go there unasked.
        transport.adoptLater = false
        transport.adoptAnswer = ["saved": 1, "adopted": 0, "known": 0]
        await again.run(only: nil)
        XCTAssertEqual(transport.events.count, before + 2)
        XCTAssertEqual(transport.events.filter { $0.type == "adopt" }.count, 3)
        XCTAssertFalse(again.enabled)
        XCTAssertTrue(again.status?.hasPrefix("Has entrado en otra memoria") == true)
        // Turned on there by the person: that memory gets everything.
        await again.enable()
        XCTAssertTrue(again.enabled)
        XCTAssertEqual(transport.uuids(of: steps).count, 12)
    }

    @MainActor
    func testOneSampleTheServerWillNeverTakeIsSetAsideAndTheRestGo() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let (sync, _) = make(source, transport, clock: clock, who: Who())
        let rows = (0..<6).map { row(clock.now.addingTimeInterval(-Double($0 + 10) * 60)) }
        source.log[steps] = rows.map { .added($0) }
        transport.badSamples = [rows[2].id.uuidString]
        await sync.enable()
        XCTAssertEqual(Set(transport.accepted), Set(rows.map(\.id.uuidString)).subtracting(transport.badSamples))
        XCTAssertTrue(sync.blocked.isEmpty)
        XCTAssertEqual(sync.skipped, 1)
        XCTAssertEqual(sync.pendingTypes, 0)
        XCTAssertEqual(sync.status, "Al día.")
    }

    @MainActor
    func testWhatHealthKitSaysChangedGoesFirstAndASlowReadBlocksNothing() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let (sync, _) = make(source, transport, clock: clock, who: Who())
        source.log[steps] = (0..<3).map { .added(row(clock.now.addingTimeInterval(-Double($0 + 10) * 60))) }
        source.log[pulse] = [.added(row(clock.now.addingTimeInterval(-600), minutes: 0))]
        transport.failSamplesAt = 1  // the history of steps does not go the first time
        await sync.enable()
        XCTAssertEqual(sync.pendingTypes, HealthCatalog.supported().count)
        await sync.run(only: [pulse])
        XCTAssertTrue(transport.uuids(of: pulse).count == 1)
        // A type already up to date goes before the histories still being sent the first time.
        source.log[pulse]?.append(.added(row(clock.now.addingTimeInterval(-60), minutes: 0)))
        let mark = transport.samples.count
        await sync.run(only: nil)
        XCTAssertEqual(transport.samples.dropFirst(mark).first?.payload["type"], .string(pulse))
        XCTAssertEqual(Set(transport.uuids(of: steps)).count, 3)

        // HealthKit says pulse changed: it goes at once.
        source.log[pulse]?.append(.added(row(clock.now.addingTimeInterval(-30), minutes: 0)))
        await sync.changed(pulse, until: clock.now.addingTimeInterval(20))
        XCTAssertEqual(transport.uuids(of: pulse).count, 3)

        // A read HealthKit does not answer in time ends the pass, but the type is not set aside.
        source.log[steps]?.append(.added(row(clock.now.addingTimeInterval(-90))))
        source.slow = [steps]
        await sync.run(only: nil)
        XCTAssertTrue(sync.status?.hasPrefix("Salud tardó demasiado") == true)
        XCTAssertTrue(sync.blocked.isEmpty)
        source.slow = []
        await sync.run(only: nil)
        XCTAssertEqual(Set(transport.uuids(of: steps)).count, 4)
    }

    @MainActor
    func testAStateWrittenByAnEarlierVersionStillReads() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let old = #"{"clientID":"c1","deviceID":"d1","anchors":{},"caughtUp":[],"held":[],"blocked":{},"# +
            #""blockedBuild":"10","sent":7,"summariesDue":false}"#
        try Data(old.utf8).write(to: directory.appendingPathComponent("state.json"))
        let state = try XCTUnwrap(HealthSyncFile(directory: directory).load())
        XCTAssertEqual(state.sent, 7)
        XCTAssertNil(state.lastConfirmed)
        let (sync, _) = make(FakeSource(), FakeTransport(), clock: Clock(), who: Who(), folder: directory)
        XCTAssertEqual(sync.sent, 7)
    }

    @MainActor
    func testSwitchedOffOnTheServerStopsEverythingAndBlocksNoType() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let (sync, _) = make(source, transport, clock: clock, who: Who())
        source.log[steps] = [.added(row(clock.now.addingTimeInterval(-600)))]
        source.log[pulse] = [.added(row(clock.now.addingTimeInterval(-600), minutes: 0))]
        transport.off = "the person switched this capability off on their Apps page"
        await sync.enable()
        XCTAssertEqual(transport.events.count, 1)
        XCTAssertTrue(sync.blocked.isEmpty)
        XCTAssertTrue(sync.status?.contains("switched this capability off") == true)
        transport.off = nil
        await sync.run(only: nil)
        XCTAssertEqual(transport.uuids(of: steps).count, 2)
        XCTAssertEqual(transport.uuids(of: pulse).count, 1)
    }

    @MainActor
    func testInTheBackgroundAPassEndsOnTimeAndTheNextGoesOn() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let (sync, _) = make(source, transport, clock: clock, who: Who())
        source.log[steps] = (0..<1_200).map { .added(row(clock.now.addingTimeInterval(-Double($0 + 10) * 60))) }
        await sync.enable()  // the whole history, in the foreground
        let before = transport.uuids(of: steps).count
        XCTAssertEqual(before, 1_200)
        source.log[steps]?.append(contentsOf: (0..<1_200).map {
            FakeSource.Entry.added(row(clock.now.addingTimeInterval(-Double($0 + 5_000) * 60)))
        })
        await sync.run(only: [steps], until: clock.now)  // no time left: nothing read
        XCTAssertEqual(transport.uuids(of: steps).count, before)
        XCTAssertEqual(sync.status, "Sigue en la próxima pasada.")
        let queried = source.queries
        await sync.run(only: [steps], until: clock.now.addingTimeInterval(20))
        XCTAssertEqual(transport.uuids(of: steps).count, 2_400)
        XCTAssertEqual(source.queries - queried, 3)  // 500 at a time in the background
    }

    @MainActor
    func testTypesWrittenTogetherGoTogetherAndOneLeftWithoutTimeGoesWithTheNextWake() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let (sync, folder) = make(source, transport, clock: clock, who: Who())
        let sleep = HKCategoryTypeIdentifier.sleepAnalysis.rawValue
        let resting = HKQuantityTypeIdentifier.restingHeartRate.rawValue
        let night = [steps, pulse, resting, sleep]
        let order = HealthCatalog.supported().map(\.identifier).filter { night.contains($0) }
        XCTAssertEqual(order, night)  // the catalog's order: the sleep goes last
        for type in night { source.log[type] = [.added(row(clock.now.addingTimeInterval(-7_200)))] }
        await sync.enable()
        XCTAssertEqual(transport.uuids().count, 4)

        // Salud de HUAWEI writes the night in the same second and HealthKit wakes the app for each type: three
        // wake-ups run out of time behind another pass, then the one for steps has 20 seconds, and a read takes 8.
        var written: [String: String] = [:]
        for type in night {
            let sample = row(clock.now.addingTimeInterval(-600))
            written[type] = sample.id.uuidString
            source.log[type]?.append(.added(sample))
        }
        for type in night where type != steps { await sync.changed(type, until: clock.now) }
        XCTAssertEqual(transport.uuids().count, 4)  // no time: nothing read
        source.onRead = { clock.now = clock.now.addingTimeInterval(8) }
        await sync.changed(steps, until: clock.now.addingTimeInterval(20))
        // That pass took the other types HealthKit named too, as many as its time allowed.
        let sent = Set(transport.uuids())
        XCTAssertEqual(night.filter { sent.contains(written[$0]!) }, [steps, pulse, resting])
        XCTAssertEqual(sync.status, "Sigue en la próxima pasada.")
        let defaults = try XCTUnwrap(UserDefaults(suiteName: "health-\(folder.lastPathComponent)"))
        XCTAssertEqual(defaults.stringArray(forKey: HealthSync.changedKey), [sleep])

        // iOS closes the app; HealthKit opens it again for a new pulse: the sleep left behind goes with it.
        let (again, _) = make(source, transport, clock: clock, who: Who(), folder: folder)
        let pulseAgain = row(clock.now.addingTimeInterval(-60), minutes: 0)
        source.log[pulse]?.append(.added(pulseAgain))
        await again.changed(pulse, until: clock.now.addingTimeInterval(20))
        XCTAssertEqual(transport.uuids(of: sleep).last, written[sleep])
        XCTAssertEqual(transport.uuids(of: pulse).last, pulseAgain.id.uuidString)
        XCTAssertEqual(again.status, "Al día.")

        // When the samples take all the time, the day summaries wait for the next pass.
        let synced = transport.events.filter { $0.type == "synced" }.count
        source.log[steps]?.append(.added(row(clock.now.addingTimeInterval(-60))))
        source.onRead = { clock.now = clock.now.addingTimeInterval(25) }
        await again.changed(steps, until: clock.now.addingTimeInterval(20))
        XCTAssertEqual(transport.events.filter { $0.type == "synced" }.count, synced)
        XCTAssertEqual(again.status, "Los resúmenes diarios siguen en la próxima pasada.")
        source.onRead = nil
        await again.run(only: nil)
        XCTAssertEqual(transport.events.filter { $0.type == "synced" }.count, synced + 1)

        // Turned off, nothing is left waiting for later.
        await again.changed(steps, until: clock.now)
        XCTAssertEqual(defaults.stringArray(forKey: HealthSync.changedKey), [steps])
        again.disable()
        XCTAssertEqual(defaults.stringArray(forKey: HealthSync.changedKey), [])
    }
}
