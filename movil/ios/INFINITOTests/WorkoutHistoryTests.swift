import XCTest
import Foundation
import HealthKit
@testable import INFINITO

final class WorkoutHistoryTests: XCTestCase {
    private let source = HealthSourceInfo(name: "Example", bundle: "example.health")

    private func record(start: Date, end: Date, id: UUID = UUID(),
                        duration: Double? = 3600, km: Double? = 12, kcal: Double? = 200) -> WorkoutRecord {
        WorkoutRecord(id: id, activity: HKWorkoutActivityType.cycling.rawValue,
                      start: start, end: end, duration: duration, kilometers: km,
                      activeKilocalories: kcal, source: source)
    }

    func testWindowCompletedAndOverlappingRecords() {
        let now = Date(timeIntervalSince1970: 1_798_000_000)
        let window = HealthReadWindow(now: now)
        let a = record(start: now.addingTimeInterval(-7200), end: now.addingTimeInterval(-3600))
        let b = record(start: now.addingTimeInterval(-5400), end: now.addingTimeInterval(-1800))
        let c = record(start: now.addingTimeInterval(-1800), end: now)
        let old = record(start: window.recentStart.addingTimeInterval(-3600), end: window.recentStart)
        let future = record(start: now, end: now.addingTimeInterval(60))
        let bad = record(start: now, end: now)
        let rows = WorkoutHistory.entries([a, b, a, c, old, future, bad], window: window)
        XCTAssertEqual(rows.map(\.record.id), [c.id, b.id, a.id])
        XCTAssertEqual(rows.map(\.overlapsAnother), [false, true, true])
        XCTAssertEqual(rows.last?.record.source, source)
        XCTAssertEqual(rows.last?.record.activityTitle, "Ciclismo")
    }

    func testOptionalQuantitiesAndRealZero() {
        let now = Date()
        let r = record(start: now.addingTimeInterval(-3600), end: now,
                       duration: .infinity, km: -1, kcal: 0)
        XCTAssertNil(r.duration)
        XCTAssertNil(r.kilometers)
        XCTAssertEqual(r.activeKilocalories, 0)
        XCTAssertNil(record(start: now, end: now, km: nil, kcal: .nan).activeKilocalories)
    }

    func testCrossMidnightSessionAndCapturedTimezone() throws {
        var c = Calendar(identifier: .gregorian)
        c.timeZone = try XCTUnwrap(TimeZone(identifier: "Europe/Madrid"))
        let now = try XCTUnwrap(c.date(from: DateComponents(year: 2026, month: 12, day: 11, hour: 10)))
        let start = try XCTUnwrap(c.date(from: DateComponents(year: 2026, month: 12, day: 10, hour: 23)))
        let end = try XCTUnwrap(c.date(from: DateComponents(year: 2026, month: 12, day: 11, hour: 1)))
        let r = record(start: start, end: end, duration: 6000)
        let rows = WorkoutHistory.entries([r], window: HealthReadWindow(now: now, calendar: c))
        XCTAssertEqual(rows.count, 1)
        XCTAssertEqual(rows.first?.record.duration, 6000)
        XCTAssertNotEqual(rows.first?.startLabel, rows.first?.endLabel)
        XCTAssertEqual(rows.first?.overlapsAnother, false)
    }
}
