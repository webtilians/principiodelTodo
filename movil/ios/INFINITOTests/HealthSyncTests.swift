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
    var observed = 0
    var stopped = 0
    var queries = 0

    func authorize(_ types: [HealthTypeInfo]) async throws { authorized += 1 }

    func changes(_ type: HealthTypeInfo, anchor: Data?, limit: Int) async throws -> HealthChanges {
        if locked { throw HealthSyncError.locked }
        queries += 1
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
            return .ok(["saved": 1, "added": rows.count, "duplicates": 0])
        case "deleted":
            guard case .array(let items)? = event.payload["deleted"] else { return .refused("no items") }
            return .ok(["saved": 1, "deleted": items.count])
        case "synced":
            return .ok(["saved": 1, "summaries": 1, "pending_days": pendingDays.isEmpty ? 0 : pendingDays.removeFirst()])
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
        XCTAssertEqual(transport.samples.count, refused)  // not tried again by this version
        // The next version of the app tries again.
        transport.refuse = []
        let (upgraded, _) = make(source, transport, clock: clock, who: who, build: "2", folder: folder)
        XCTAssertTrue(upgraded.enabled)
        await upgraded.run(only: nil)
        XCTAssertEqual(transport.uuids(of: pulse).count, 2)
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
    func testANewSignInSendsEverythingAgainAndErasingForgetsItAll() async throws {
        let source = FakeSource()
        let transport = FakeTransport()
        let clock = Clock()
        let who = Who()
        let (sync, _) = make(source, transport, clock: clock, who: who)
        source.log[steps] = (0..<5).map { .added(row(clock.now.addingTimeInterval(-Double($0 + 10) * 60))) }
        await sync.enable()
        XCTAssertEqual(transport.uuids(of: steps).count, 5)
        who.session = ("c2", "d2")  // a new sign-in is a new folder on the server
        await sync.run(only: nil)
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
        source.locked = false
        who.session = nil
        await sync.run(only: nil)
        XCTAssertTrue(transport.events.isEmpty)
        sync.disable()
        XCTAssertEqual(source.stopped, 1)
        XCTAssertFalse(sync.enabled)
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
}
