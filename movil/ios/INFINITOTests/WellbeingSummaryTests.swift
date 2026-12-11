import XCTest
import Foundation
@testable import INFINITO

final class WellbeingSummaryTests: XCTestCase {
    private func window() throws -> HealthReadWindow {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = try XCTUnwrap(TimeZone(identifier: "Europe/Madrid"))
        let now = try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 12, day: 11, hour: 10)))
        return HealthReadWindow(now: now, calendar: calendar)
    }

    private func row(_ metric: HealthMetric, history: [HealthDayValue] = [],
                     cardiac: [HealthCardiacDay] = [], sleep: [SleepNightResult] = [],
                     workouts: [WorkoutEntry] = [], failed: Bool = false) -> HealthMetricResult {
        HealthMetricResult(metric: metric, sources: [], history: history, cardiac: cardiac,
                           sleep: sleep, workouts: workouts, coverage: [], coverageLimited: false,
                           sourceFailed: false, totalFailed: failed)
    }

    func testCoverageZeroAndPartialDay() throws {
        let w = try window()
        let history = w.history([w.days[0].start: 0, w.days[2].start: 600, w.todayStart: 9000])
        let summary = WellbeingSummary.build(results: [row(.steps, history: history),
                                                        row(.activeEnergy, failed: true)], window: w)
        XCTAssertEqual(summary.days.count, 7)
        XCTAssertEqual(summary.days[0].values[.steps], .recorded(0))
        XCTAssertEqual(summary.days[1].values[.steps], .unavailable)
        XCTAssertEqual(summary.days[1].values[.activeEnergy], .failed)
        XCTAssertEqual(summary.days[1].values[.sleep], .notSelected)
        XCTAssertEqual(summary.days.last?.values[.steps], .recorded(9000))
        XCTAssertEqual(summary.averages.first?.average, 300)
        XCTAssertEqual(summary.averages.first?.observedDays, 2)
        XCTAssertEqual(summary.averages.first?.expectedDays, 6)
        XCTAssertNil(summary.averages.last?.average)
    }

    func testSleepConflictAndNoSleepEvidence() throws {
        let w = try window()
        let nights = w.sleepNights
        let sleep = [
            SleepNightResult(night: nights[0], summary: SleepSummary(inBed: 8 * 3600)),
            SleepNightResult(night: nights[1], summary: SleepSummary(core: 6 * 3600, stateConflict: 60)),
            SleepNightResult(night: nights[2], summary: SleepSummary(core: 5 * 3600, deep: 2 * 3600)),
            SleepNightResult(night: nights[6], summary: SleepSummary(core: 2 * 3600))
        ]
        let s = WellbeingSummary.build(results: [row(.sleep, sleep: sleep)], window: w)
        XCTAssertEqual(s.days[0].values[.sleep], .unavailable)
        XCTAssertTrue(s.days[1].sleepStateConflict)
        XCTAssertEqual(s.days[1].values[.sleep], .unavailable)
        XCTAssertEqual(s.days[2].values[.sleep], .recorded(7 * 3600))
        XCTAssertEqual(s.averages.first?.average, 7 * 3600)
        XCTAssertEqual(s.averages.first?.observedDays, 1)
    }

    func testCardiacDailyMeansAndDateAlignment() throws {
        let w = try window()
        let first = try XCTUnwrap(HealthCardiacStats(minimum: 50, average: 60, maximum: 100))
        let second = try XCTUnwrap(HealthCardiacStats(minimum: 60, average: 80, maximum: 120))
        let cardiac = [HealthCardiacDay(day: w.days[4], statistics: second),
                       HealthCardiacDay(day: w.days[1], statistics: first)]
        let s = WellbeingSummary.build(results: [row(.heartRate, cardiac: cardiac)], window: w)
        XCTAssertEqual(s.days[1].values[.heartRate], .recorded(60))
        XCTAssertEqual(s.days[4].values[.heartRate], .recorded(80))
        XCTAssertEqual(s.averages.first?.average, 70)
        XCTAssertEqual(s.averages.first?.observedDays, 2)
    }

    func testWorkoutRecordsNotUniqueActivityAndMidnight() throws {
        let w = try window()
        let end = w.days[2].start
        let source = HealthSourceInfo(name: "Example", bundle: "example.health")
        let records = (0..<2).map { offset in
            WorkoutRecord(id: UUID(), activity: 13,
                start: end.addingTimeInterval(-3600 + Double(offset)), end: end,
                duration: 3600, kilometers: 10, activeKilocalories: 100, source: source)
        }
        let s = WellbeingSummary.build(results: [row(.workouts,
            workouts: WorkoutHistory.entries(records, window: w))], window: w)
        XCTAssertEqual(s.days[1].values[.workouts], .unavailable)
        XCTAssertEqual(s.days[2].values[.workouts], .workoutRecords(count: 2, overlapping: 2))
        XCTAssertTrue(s.averages.isEmpty)
    }

    func testEmptyAndInvalidValues() throws {
        let w = try window()
        let empty = WellbeingSummary.build(results: [], window: w)
        XCTAssertTrue(empty.averages.isEmpty)
        XCTAssertTrue(empty.days.allSatisfy { $0.values[.steps] == .notSelected })
        let invalid = row(.steps, history: [HealthDayValue(day: w.days[0], value: .infinity)])
        let s = WellbeingSummary.build(results: [invalid], window: w)
        XCTAssertNil(s.averages.first?.average)
        XCTAssertEqual(s.averages.first?.observedDays, 0)
    }
}
