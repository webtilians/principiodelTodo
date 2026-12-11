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
    var cardiacQueried: [HealthMetric] = []
    var cardiacTotals: [HealthMetric: HealthCardiacStats] = [:]
    var failCardiac: Set<HealthMetric> = []
    var onCardiac: (() -> Void)?
    var sleepQueried = 0
    var sleepValues: [SleepSample] = []
    var failSleep = false
    var onSleep: (() -> Void)?
    var workoutsQueried = 0
    var workoutValues: [WorkoutRecord] = []
    var failWorkouts = false
    var onWorkout: (() -> Void)?
    var visibleSources: [HealthMetric: [HealthSourceInfo]] = [:]
    var failSources: Set<HealthMetric> = []
    var onAuthorize: (() -> Void)?
    var latestQueried: [HealthSourceInfo] = []
    var latestDates: [HealthSourceInfo: Date] = [:]
    var failLatest: Set<HealthSourceInfo> = []
    var onLatest: (() -> Void)?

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

    func cardiacStatistics(for metric: HealthMetric, window: HealthReadWindow) async throws -> [Date: HealthCardiacStats] {
        cardiacQueried.append(metric)
        onCardiac?()
        if failCardiac.contains(metric) { throw TestError.failed }
        guard let value = cardiacTotals[metric] else { return [:] }
        return [window.todayStart: value]
    }

    func sleepSamples(window: HealthReadWindow) async throws -> [SleepSample] {
        sleepQueried += 1
        onSleep?()
        if failSleep { throw TestError.failed }
        return sleepValues
    }

    func workoutRecords(window: HealthReadWindow) async throws -> [WorkoutRecord] {
        workoutsQueried += 1
        onWorkout?()
        if failWorkouts { throw TestError.failed }
        return workoutValues
    }

    func clearSourceHandles() {}

    func latestSampleEnd(for metric: HealthMetric, source: HealthSourceInfo, window: HealthReadWindow) async throws -> Date? {
        latestQueried.append(source)
        onLatest?()
        if failLatest.contains(source) { throw TestError.failed }
        return latestDates[source]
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
        XCTAssertNotNil(HealthMetric.heartRate.cardiacUnit)
        XCTAssertNotNil(HealthMetric.heartRateVariability.cardiacUnit)
        XCTAssertNil(HealthMetric.steps.cardiacUnit)
        XCTAssertEqual(HealthMetric.heartRateVariability.sampleType?.identifier,
                       HKQuantityTypeIdentifier.heartRateVariabilitySDNN.rawValue)
        XCTAssertTrue(HealthMetric.heartRate.display(72)?.hasSuffix(" lpm") == true)
        XCTAssertTrue(HealthMetric.heartRateVariability.display(40)?.hasSuffix(" ms") == true)
        XCTAssertNil(HealthMetric.heartRate.display(0))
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
        XCTAssertEqual(reader.cardiacQueried, [.heartRate])
        XCTAssertEqual(model.rows.last?.cardiac.count, 7)
        XCTAssertTrue(model.rows.last?.cardiac.allSatisfy { $0.statistics == nil } == true)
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

    func testCardiacValidationAndMissingDays() throws {
        XCTAssertNil(HealthCardiacStats(minimum: -1, average: 2, maximum: 3))
        XCTAssertNil(HealthCardiacStats(minimum: 1, average: .nan, maximum: 3))
        XCTAssertNil(HealthCardiacStats(minimum: 1, average: 4, maximum: 3))
        XCTAssertNil(HealthCardiacStats(minimum: 1, average: 2, maximum: .infinity))
        let window = HealthReadWindow(now: Date(timeIntervalSince1970: 1_798_000_000))
        let stats = try XCTUnwrap(HealthCardiacStats(minimum: 55, average: 72, maximum: 110))
        let zero = try XCTUnwrap(HealthCardiacStats(minimum: 0, average: 0, maximum: 0))
        let rows = window.cardiacHistory([window.todayStart: stats, window.recentStart: zero], metric: .heartRate)
        XCTAssertEqual(rows.count, 7)
        XCTAssertNil(rows.first?.statistics)
        XCTAssertTrue(rows.dropLast().allSatisfy { $0.statistics == nil })
        XCTAssertEqual(rows.last?.statistics, stats)
        XCTAssertEqual(rows.last?.day.partial, true)
        XCTAssertEqual(window.cardiacHistory([window.recentStart: zero], metric: .heartRateVariability)
            .first?.statistics, zero)
        XCTAssertTrue(window.cardiacHistory([window.todayStart: stats], metric: .steps).isEmpty)
    }

    @MainActor
    func testCardiacSelectionAndIndependentFailure() async throws {
        let reader = FakeHealthReader()
        let stats = try XCTUnwrap(HealthCardiacStats(minimum: 55, average: 72, maximum: 110))
        reader.cardiacTotals[.heartRate] = stats
        reader.failCardiac = [.heartRateVariability]
        let model = HealthInventory(reader: reader)
        model.selection = [.heartRate, .heartRateVariability, .sleep]
        await model.read()
        XCTAssertEqual(reader.authorized, Set([.heartRate, .heartRateVariability, .sleep]))
        XCTAssertEqual(reader.cardiacQueried, [.heartRate, .heartRateVariability])
        XCTAssertTrue(reader.historyQueried.isEmpty)
        XCTAssertEqual(model.rows.first?.cardiac.last?.statistics, stats)
        XCTAssertEqual(model.rows[1].totalFailed, true)
        XCTAssertTrue(model.rows[1].cardiac.isEmpty)
        XCTAssertTrue(model.rows[2].cardiac.isEmpty)
        XCTAssertFalse(model.busy)
    }

    @MainActor
    func testClearDuringCardiacReadDiscardsLateResult() async throws {
        let reader = FakeHealthReader()
        reader.cardiacTotals[.heartRate] = try XCTUnwrap(HealthCardiacStats(minimum: 55, average: 72, maximum: 110))
        let model = HealthInventory(reader: reader)
        model.selection = [.heartRate, .heartRateVariability]
        reader.onCardiac = { model.clear() }
        await model.read()
        XCTAssertEqual(reader.cardiacQueried, [.heartRate])
        XCTAssertTrue(model.rows.isEmpty)
        XCTAssertNil(model.readAt)
        XCTAssertNil(model.status)
        XCTAssertFalse(model.busy)
        reader.onCardiac = nil
    }

    @MainActor
    func testSleepOnlyWhenSelectedAndIndependentFailure() async {
        let reader = FakeHealthReader()
        let model = HealthInventory(reader: reader)
        model.selection = [.steps]
        await model.read()
        XCTAssertEqual(reader.sleepQueried, 0)
        model.selection = [.steps, .sleep]
        reader.totals[.steps] = 100
        reader.failSleep = true
        await model.read()
        XCTAssertEqual(reader.sleepQueried, 1)
        XCTAssertEqual(model.rows.first?.history.last?.value, 100)
        XCTAssertEqual(model.rows.last?.totalFailed, true)
        XCTAssertTrue(model.rows.last?.sleep.isEmpty == true)
        reader.failSleep = false
        await model.read()
        XCTAssertEqual(model.rows.last?.sleep.count, 7)
        XCTAssertTrue(model.rows.last?.sleep.allSatisfy { $0.summary == nil } == true)
    }

    @MainActor
    func testClearDuringSleepReadDiscardsLateResult() async {
        let reader = FakeHealthReader()
        let model = HealthInventory(reader: reader)
        model.selection = [.sleep, .workouts]
        reader.onSleep = { model.clear() }
        await model.read()
        XCTAssertEqual(reader.queried, [.sleep])
        XCTAssertTrue(model.rows.isEmpty)
        XCTAssertNil(model.readAt)
        XCTAssertFalse(model.busy)
        reader.onSleep = nil
    }

    @MainActor
    func testWorkoutSelectionAndFailure() async {
        let reader = FakeHealthReader()
        let model = HealthInventory(reader: reader)
        model.selection = [.steps]
        await model.read()
        XCTAssertEqual(reader.workoutsQueried, 0)
        model.selection = [.steps, .workouts]
        reader.totals[.steps] = 100
        reader.failWorkouts = true
        await model.read()
        XCTAssertEqual(reader.workoutsQueried, 1)
        XCTAssertEqual(model.rows.first?.history.last?.value, 100)
        XCTAssertEqual(model.rows.last?.totalFailed, true)
        reader.failWorkouts = false
        let now = Date(timeIntervalSince1970: 1_798_000_000)
        let record = WorkoutRecord(id: UUID(), activity: HKWorkoutActivityType.cycling.rawValue,
            start: now.addingTimeInterval(-3600), end: now, duration: 3000,
            kilometers: 12, activeKilocalories: nil,
            source: HealthSourceInfo(name: "Example", bundle: "example.health"))
        reader.workoutValues = [record]
        await model.read(now: now)
        XCTAssertEqual(model.rows.last?.workouts.first?.record, record)
        XCTAssertEqual(model.rows.last?.totalFailed, false)
        XCTAssertTrue(reader.cardiacQueried.isEmpty)
        XCTAssertEqual(reader.sleepQueried, 0)
    }

    @MainActor
    func testClearDuringWorkoutReadDiscardsLateResult() async {
        let reader = FakeHealthReader()
        let model = HealthInventory(reader: reader)
        model.selection = [.workouts]
        reader.onWorkout = { model.clear() }
        await model.read()
        XCTAssertEqual(reader.workoutsQueried, 1)
        XCTAssertTrue(model.rows.isEmpty)
        XCTAssertNil(model.readAt)
        XCTAssertFalse(model.busy)
        reader.onWorkout = nil
    }

    @MainActor
    func testSourceRecencyExplicitAndIndependentErrors() async {
        let reader = FakeHealthReader()
        let model = HealthInventory(reader: reader)
        let huawei = HealthSourceInfo(name: "Huawei Salud", bundle: "com.huawei.example")
        let other = HealthSourceInfo(name: "iPhone", bundle: "example.phone")
        let now = Date(timeIntervalSince1970: 1_798_000_000)
        reader.visibleSources[.steps] = [other, huawei]
        reader.latestDates[huawei] = now
        reader.failLatest = [other]
        reader.totals[.steps] = 100
        model.selection = [.steps]
        await model.read(now: now)
        XCTAssertTrue(reader.latestQueried.isEmpty)
        model.checkSourceRecency = true
        await model.read(now: now)
        XCTAssertEqual(reader.latestQueried, [huawei, other])
        XCTAssertEqual(model.rows.first?.history.last?.value, 100)
        let rows = HealthCoverageRow.rows(from: model.rows)
        XCTAssertEqual(rows.count, 7)
        XCTAssertEqual(rows.first?.state, .huaweiCandidate)
        XCTAssertEqual(rows.first?.latestHuaweiEnd, now)
        XCTAssertEqual(rows.first?.details.last?.failed, true)
        XCTAssertEqual(rows[1].state, .notSelected)
        XCTAssertEqual(model.rows.first?.sourceFailed, false)
    }

    @MainActor
    func testSourceCoverageLimitsAndLateResult() async {
        let reader = FakeHealthReader()
        let model = HealthInventory(reader: reader)
        let sources = (0..<10).map { HealthSourceInfo(name: "Source \($0)", bundle: "example.\($0)") }
        reader.visibleSources[.steps] = sources
        model.selection = [.steps]
        model.checkSourceRecency = true
        await model.read()
        XCTAssertEqual(reader.latestQueried.count, 8)
        XCTAssertEqual(model.rows.first?.sources.count, 10)
        XCTAssertEqual(model.rows.first?.coverageLimited, true)
        reader.latestQueried = []
        reader.onLatest = { model.clear() }
        await model.read()
        XCTAssertEqual(reader.latestQueried.count, 1)
        XCTAssertTrue(model.rows.isEmpty)
        XCTAssertNil(model.readAt)
        XCTAssertFalse(model.busy)
        reader.onLatest = nil
    }

    @MainActor
    func testCoverageStatesWithoutRecency() async {
        let reader = FakeHealthReader()
        let model = HealthInventory(reader: reader)
        model.selection = [.steps, .heartRate, .sleep]
        reader.visibleSources[.steps] = [HealthSourceInfo(name: "iPhone", bundle: "example.phone")]
        reader.failSources = [.sleep]
        await model.read()
        let rows = HealthCoverageRow.rows(from: model.rows)
        XCTAssertEqual(rows[0].state, .otherSourcesOnly)
        XCTAssertEqual(rows[3].state, .noVisibleSources)
        XCTAssertEqual(rows[5].state, .sourceError)
        XCTAssertEqual(rows[6].state, .notSelected)
        XCTAssertTrue(reader.latestQueried.isEmpty)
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
