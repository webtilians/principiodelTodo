import XCTest
import HealthKit
@testable import INFINITO

private enum ExplorerTestError: Error { case failed }

@MainActor
private final class FakeExplorer: HealthExploring {
    var available = true
    var types: [HealthTypeInfo]
    var authorized: [HealthTypeInfo] = []
    var stored: [String: [HealthSampleRow]] = [:]
    var failing: Set<String> = []
    var onNewest: (() -> Void)?

    init(types: [HealthTypeInfo]) { self.types = types }

    func supported() -> [HealthTypeInfo] { types }

    func authorize(_ types: [HealthTypeInfo]) async throws { authorized = types }

    func newestStart(_ type: HealthTypeInfo, before: Date?) async throws -> Date? {
        onNewest?()
        if failing.contains(type.id) { throw ExplorerTestError.failed }
        return (stored[type.id] ?? []).map(\.start).filter { before == nil || $0 < before! }.max()
    }

    func oldestStart(_ type: HealthTypeInfo, from: Date?) async throws -> Date? {
        if failing.contains(type.id) { throw ExplorerTestError.failed }
        return (stored[type.id] ?? []).map(\.start).filter { from == nil || $0 >= from! }.min()
    }

    func samples(_ type: HealthTypeInfo, from: Date, to: Date, limit: Int) async throws -> [HealthSampleRow] {
        if failing.contains(type.id) { throw ExplorerTestError.failed }
        return Array((stored[type.id] ?? []).filter { $0.start < to && $0.end >= from }.prefix(limit))
    }

    func count(_ type: HealthTypeInfo, progress: @escaping (Int) -> Void) async throws -> Int {
        let total = stored[type.id]?.count ?? 0
        progress(total / 2)
        progress(total)
        return total
    }
}

final class HealthExplorerTests: XCTestCase {
    private func info(_ identifier: String) throws -> HealthTypeInfo {
        try XCTUnwrap(HealthCatalog.all.first { $0.identifier == identifier }, identifier)
    }

    private func madrid() throws -> Calendar {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = try XCTUnwrap(TimeZone(identifier: "Europe/Madrid"))
        return calendar
    }

    private func sample(_ start: Date, minutes: Double = 0, value: Double = 60) -> HealthSampleRow {
        HealthSampleRow(id: UUID(), start: start, end: start.addingTimeInterval(minutes * 60), value: value,
                        extras: [:], source: HealthSourceInfo(name: "Salud Huawei: Europa", bundle: "com.huawei.health"),
                        device: "Watch", userEntered: false)
    }

    @MainActor
    func testOneRequestForEveryTypeAndTheOnesWithSamplesListedByGroup() async throws {
        let steps = try info(HKQuantityTypeIdentifier.stepCount.rawValue)
        let pulse = try info(HKQuantityTypeIdentifier.heartRate.rawValue)
        let sleep = try info(HKCategoryTypeIdentifier.sleepAnalysis.rawValue)
        let water = try info(HKQuantityTypeIdentifier.dietaryWater.rawValue)
        let weight = try info(HKQuantityTypeIdentifier.bodyMass.rawValue)
        let reader = FakeExplorer(types: [sleep, water, pulse, weight, steps])
        let now = Date(timeIntervalSince1970: 1_765_353_600)
        reader.stored[steps.id] = [sample(now)]
        reader.stored[pulse.id] = [sample(now), sample(now.addingTimeInterval(600))]
        reader.stored[sleep.id] = [sample(now, minutes: 60, value: 4)]
        reader.failing = [weight.id]
        let model = HealthExplorer(reader: reader)
        await model.scan()
        XCTAssertEqual(reader.authorized.map(\.id), [steps.id, pulse.id, weight.id, sleep.id, water.id])
        XCTAssertEqual(model.groups.map { $0.group }, [.activity, .heart, .sleep])
        XCTAssertEqual(model.rows.first { $0.id == pulse.id }?.newest, now.addingTimeInterval(600))
        XCTAssertEqual(model.withoutSamples.map(\.id), [water.id])
        XCTAssertEqual(model.failed.map(\.id), [weight.id])
        XCTAssertEqual(model.looked, 5)
        XCTAssertFalse(model.busy)
        XCTAssertTrue(model.status?.hasPrefix("3 de 5 tipos") == true)
    }

    @MainActor
    func testNothingIsReadWithoutHealthAndLeavingDropsAScan() async throws {
        let steps = try info(HKQuantityTypeIdentifier.stepCount.rawValue)
        let reader = FakeExplorer(types: [steps])
        reader.available = false
        let model = HealthExplorer(reader: reader)
        await model.scan()
        XCTAssertTrue(reader.authorized.isEmpty)
        reader.available = true
        reader.stored[steps.id] = [sample(Date())]
        reader.onNewest = { model.clear() }
        await model.scan()
        XCTAssertTrue(model.rows.isEmpty)
        XCTAssertNil(model.status)
        XCTAssertFalse(model.busy)
    }

    @MainActor
    func testATypeOpensOnItsNewestDayWithEverySampleInOrderAndItsNeighbours() async throws {
        let calendar = try madrid()
        let pulse = try info(HKQuantityTypeIdentifier.heartRate.rawValue)
        func at(_ day: Int, _ hour: Int, _ minute: Int = 0) throws -> Date {
            try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 12, day: day, hour: hour, minute: minute)))
        }
        let reader = FakeExplorer(types: [pulse])
        reader.stored[pulse.id] = [sample(try at(5, 20)), sample(try at(1, 9)), sample(try at(9, 7)),
                                   sample(try at(5, 8)), sample(try at(5, 8), minutes: 1), sample(try at(4, 23, 30), minutes: 60)]
        let model = HealthTypeExplorer(info: pulse, reader: reader, calendar: calendar)
        await model.start()
        XCTAssertTrue(model.started)
        XCTAssertEqual(model.day, calendar.startOfDay(for: try at(9, 7)))
        XCTAssertEqual(model.oldest, try at(1, 9))
        XCTAssertEqual(model.newest, try at(9, 7))
        XCTAssertEqual(model.samples.count, 1)
        XCTAssertEqual(model.previousDay, calendar.startOfDay(for: try at(5, 0)))
        XCTAssertNil(model.nextDay)
        await model.older()
        // The night that started at 23:30 the day before is on this day too; same start, shorter first.
        XCTAssertEqual(model.samples.map(\.start), [try at(4, 23, 30), try at(5, 8), try at(5, 8), try at(5, 20)])
        XCTAssertEqual(model.samples[1].end, try at(5, 8))
        XCTAssertEqual(model.previousDay, calendar.startOfDay(for: try at(4, 0)))
        XCTAssertEqual(model.nextDay, calendar.startOfDay(for: try at(9, 0)))
        XCTAssertFalse(model.busy)
        await model.newer()
        XCTAssertEqual(model.day, calendar.startOfDay(for: try at(9, 0)))
    }

    @MainActor
    func testADayComesInPagesAndStopsAtTwentyThousand() async throws {
        let calendar = try madrid()
        let pulse = try info(HKQuantityTypeIdentifier.heartRate.rawValue)
        let morning = try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 12, day: 9, hour: 6)))
        let reader = FakeExplorer(types: [pulse])
        reader.stored[pulse.id] = (0...HealthTypeExplorer.dayLimit).map { sample(morning.addingTimeInterval(Double($0))) }
        let model = HealthTypeExplorer(info: pulse, reader: reader, calendar: calendar)
        await model.start()
        XCTAssertTrue(model.truncated)
        XCTAssertEqual(model.samples.count, HealthTypeExplorer.dayLimit)
        XCTAssertEqual(model.visible.count, HealthTypeExplorer.pageSize)
        XCTAssertEqual(model.remaining, HealthTypeExplorer.dayLimit - HealthTypeExplorer.pageSize)
        model.showMore()
        XCTAssertEqual(model.visible.count, 2 * HealthTypeExplorer.pageSize)
    }

    @MainActor
    func testCountingIsAskedForAndAFailureIsNotAnAbsence() async throws {
        let pulse = try info(HKQuantityTypeIdentifier.heartRate.rawValue)
        let reader = FakeExplorer(types: [pulse])
        reader.stored[pulse.id] = (0..<7).map { sample(Date(timeIntervalSince1970: 1_765_353_600 + Double($0) * 60)) }
        let model = HealthTypeExplorer(info: pulse, reader: reader, calendar: try madrid())
        await model.start()
        XCTAssertNil(model.counted)
        model.countAll()
        await model.waitForCount()
        XCTAssertEqual(model.counted, 7)
        XCTAssertNil(model.counting)

        reader.failing = [pulse.id]
        await model.start()
        XCTAssertTrue(model.failed)
        XCTAssertNil(model.day)
        XCTAssertNil(model.counted)

        reader.failing = []
        reader.stored[pulse.id] = []
        await model.start()
        XCTAssertFalse(model.failed)
        XCTAssertNil(model.day)
        XCTAssertTrue(model.samples.isEmpty)
    }
}
