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

    func today(for metric: HealthMetric, window: HealthReadWindow) async throws -> Double? {
        totals[metric]
    }

    enum TestError: Error { case failed }
}

final class HealthInventoryTests: XCTestCase {
    func testReadTypesAndUnits() {
        XCTAssertEqual(HealthMetric.allCases.count, 7)
        XCTAssertEqual(HealthMetric.steps.sampleType?.identifier, HKQuantityTypeIdentifier.stepCount.rawValue)
        XCTAssertEqual(HealthMetric.sleep.sampleType?.identifier, HKCategoryTypeIdentifier.sleepAnalysis.rawValue)
        XCTAssertNotNil(HealthMetric.workouts.sampleType)
        XCTAssertNil(HealthMetric.heartRate.todayUnit)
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
