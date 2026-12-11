import XCTest
import Foundation
import HealthKit
@testable import INFINITO

@MainActor
private final class FakeHealthReader: HealthReading {
    var available = true
    var authorized: Set<HealthMetric> = []
    var queried: [HealthMetric] = []
    var totals: [HealthMetric: Double] = [:]
    var historyQueried: [HealthMetric] = []
    var failTotals: Set<HealthMetric> = []
    var visibleSources: [HealthMetric: [HealthSourceInfo]] = [:]
    var failSources: Set<HealthMetric> = []
    var onAuthorize: (() -> Void)?

    func authorize(_ metrics: Set<HealthMetric>) async throws {
        authorized = metrics
        onAuthorize?()
    }

    func sources(for metric: HealthMetric, window: HealthReadWindow) async throws -> [HealthSourceInfo] {
        queried.append(metric)
        if failSources.contains(metric) { throw TestError.failed }
        return visibleSources[metric] ?? []
    }

    func dailyTotals(for metric: HealthMetric, window: HealthReadWindow) async throws -> [Date: Double] {
        historyQueried.append(metric)
        if failTotals.contains(metric) { throw TestError.failed }
        guard let value = totals[metric] else { return [:] }
        return [window.todayStart: value]
    }

    enum TestError: Error { case failed }
}

final class HealthInventoryTests: XCTestCase {
    func testReadTypesAndUnits() {
        XCTAssertEqual(HealthMetric.allCases.count, 7)
        XCTAssertEqual(HealthMetric.steps.sampleType?.identifier, HKQuantityTypeIdentifier.stepCount.rawValue)
        XCTAssertEqual(HealthMetric.sleep.sampleType?.identifier, HKCategoryTypeIdentifier.sleepAnalysis.rawValue)
        XCTAssertNotNil(HealthMetric.workouts.sampleType)
        XCTAssertNil(HealthMetric.heartRate.dailyUnit)
        XCTAssertNotNil(HealthMetric.activeEnergy.dailyUnit)
        XCTAssertTrue(HealthMetric.activeEnergy.display(12)?.hasSuffix(" kcal") == true)
        XCTAssertNil(HealthMetric.steps.display(nil))
        XCTAssertNil(HealthMetric.steps.display(-1))
        XCTAssertNil(HealthMetric.steps.display(.infinity))
        XCTAssertNotNil(HealthMetric.steps.display(0))
    }

    func testCivilWindowAcrossDaylightSaving() throws {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = try XCTUnwrap(TimeZone(identifier: "Europe/Madrid"))
        let now = try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 3, day: 30, hour: 12)))
        let window = HealthReadWindow(now: now, calendar: calendar)
        XCTAssertEqual(calendar.component(.day, from: window.recentStart), 24)
        XCTAssertEqual(calendar.component(.hour, from: window.recentStart), 0)
        XCTAssertEqual(window.todayStart.timeIntervalSince(window.recentStart), 143 * 3600, accuracy: 1)
        XCTAssertEqual(window.end, now)
        XCTAssertEqual(window.days.count, 7)
        XCTAssertEqual(window.days.last?.partial, true)
        XCTAssertEqual(window.days.filter { $0.partial }.count, 1)
        XCTAssertTrue(window.days.contains { $0.nextStart.timeIntervalSince($0.start) == 23 * 3600 })
    }

    @MainActor
    func testNoReadUntilSelectedAndExplicitlyRequested() async {
        let reader = FakeHealthReader()
        let model = HealthInventory(reader: reader)
        await model.read()
        XCTAssertTrue(reader.queried.isEmpty)
        model.selection = [.steps, .heartRate]
        XCTAssertTrue(reader.queried.isEmpty)
        reader.totals[.steps] = 123
        reader.visibleSources[.steps] = [HealthSourceInfo(name: "Example source", bundle: "example.health")]
        await model.read()
        XCTAssertEqual(reader.authorized, Set([.steps, .heartRate]))
        XCTAssertEqual(reader.queried, [.steps, .heartRate])
        XCTAssertEqual(reader.historyQueried, [.steps])
        XCTAssertEqual(model.rows.first?.history.count, 7)
        XCTAssertTrue(model.rows.first?.history.dropLast().allSatisfy { $0.value == nil } == true)
        XCTAssertEqual(model.rows.first?.history.last?.value, 123)
        XCTAssertEqual(model.rows.count, 2)
        XCTAssertEqual(model.rows.first?.sources.first?.bundle, "example.health")
        XCTAssertNotNil(model.rows.first?.today)
        XCTAssertNil(model.rows.last?.today)
        XCTAssertEqual(model.rows.last?.sources, [])
        XCTAssertFalse(model.busy)
    }

    @MainActor
    func testSourceFailureDistinctFromEmptyAndSelectionClears() async {
        let reader = FakeHealthReader()
        reader.failSources = [.sleep]
        let model = HealthInventory(reader: reader)
        model.selection = [.steps, .sleep]
        await model.read()
        XCTAssertEqual(model.rows.first?.sourceFailed, false)
        XCTAssertEqual(model.rows.last?.sourceFailed, true)
        XCTAssertNil(model.rows.first?.today)
        model.selection = [.workouts]
        XCTAssertTrue(model.rows.isEmpty)
        XCTAssertNil(model.readAt)
    }

    func testMissingAndInvalidValuesAreNotZero() throws {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = try XCTUnwrap(TimeZone(identifier: "Europe/Madrid"))
        let now = try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 10, day: 26, hour: 12)))
        let window = HealthReadWindow(now: now, calendar: calendar)
        XCTAssertEqual(window.days.count, 7)
        XCTAssertTrue(window.days.contains { $0.nextStart.timeIntervalSince($0.start) == 25 * 3600 })
        let rows = window.history([window.days[0].start: 0, window.days[1].start: -1,
                                   window.days[2].start: .nan, window.days[3].start: .infinity,
                                   window.todayStart: 145])
        XCTAssertEqual(rows.map(\.value), [0, nil, nil, nil, nil, nil, 145])
        XCTAssertEqual(rows.last?.day.partial, true)
    }

    @MainActor
    func testEnergyHistoryAndIndependentFailure() async {
        let reader = FakeHealthReader()
        reader.totals[.activeEnergy] = 250
        reader.failTotals = [.steps]
        let model = HealthInventory(reader: reader)
        model.selection = [.steps, .activeEnergy, .sleep]
        await model.read()
        XCTAssertEqual(reader.historyQueried, [.steps, .activeEnergy])
        XCTAssertEqual(model.rows.first?.totalFailed, true)
        XCTAssertEqual(model.rows.first?.history.count, 0)
        XCTAssertEqual(model.rows[1].history.last?.value, 250)
        XCTAssertTrue(model.rows[1].today?.hasSuffix(" kcal") == true)
        XCTAssertTrue(model.rows[2].history.isEmpty)
        model.clear()
        XCTAssertTrue(model.rows.isEmpty)
        XCTAssertNil(model.readAt)
    }

    @MainActor
    func testClearDuringAuthorizationDiscardsLateResult() async {
        let reader = FakeHealthReader()
        let model = HealthInventory(reader: reader)
        model.selection = [.steps]
        reader.onAuthorize = { model.clear() }
        await model.read()
        XCTAssertTrue(reader.queried.isEmpty)
        XCTAssertTrue(model.rows.isEmpty)
        XCTAssertNil(model.status)
        XCTAssertFalse(model.busy)
        reader.onAuthorize = nil
    }
}
