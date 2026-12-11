import XCTest
import Foundation
import HealthKit
@testable import INFINITO

final class SleepHistoryTests: XCTestCase {
    private func calendar() throws -> Calendar {
        var c = Calendar(identifier: .gregorian)
        c.timeZone = try XCTUnwrap(TimeZone(identifier: "Europe/Madrid"))
        return c
    }

    func testOverlappingStagesAndConflictingStates() throws {
        let c = try calendar()
        let now = try XCTUnwrap(c.date(from: DateComponents(year: 2026, month: 12, day: 11, hour: 15)))
        let night = try XCTUnwrap(HealthReadWindow(now: now, calendar: c).sleepNights.last)
        func sample(_ a: Double, _ b: Double, _ stage: SleepStage) -> SleepSample {
            SleepSample(start: night.start.addingTimeInterval(a * 3600),
                        end: night.start.addingTimeInterval(b * 3600), stage: stage)
        }
        let samples = [sample(10, 20, .inBed), sample(11, 19, .unspecified),
                       sample(11, 14, .core), sample(11, 14, .core),
                       sample(13, 15, .deep), sample(15, 17, .rem),
                       sample(16, 17, .awake), sample(19, 20, .awake)]
        let s = try XCTUnwrap(SleepHistory.summarize(samples, night: night))
        XCTAssertEqual(s.asleep, 7 * 3600)
        XCTAssertEqual(s.inBed, 10 * 3600)
        XCTAssertEqual(s.core, 2 * 3600)
        XCTAssertEqual(s.deep, 3600)
        XCTAssertEqual(s.rem, 3600)
        XCTAssertEqual(s.unspecified, 2 * 3600)
        XCTAssertEqual(s.stageConflict, 3600)
        XCTAssertEqual(s.stateConflict, 3600)
        XCTAssertEqual(s.awake, 3600)
    }

    func testNoonWindowsClipAndKeepOvernightTogether() throws {
        let c = try calendar()
        let now = try XCTUnwrap(c.date(from: DateComponents(year: 2026, month: 12, day: 11, hour: 7)))
        let window = HealthReadWindow(now: now, calendar: c)
        let night = try XCTUnwrap(window.sleepNights.last)
        XCTAssertEqual(window.sleepNights.count, 7)
        XCTAssertTrue(night.partial)
        XCTAssertEqual(c.component(.hour, from: night.start), 12)
        XCTAssertEqual(night.end, now)
        let start = try XCTUnwrap(c.date(from: DateComponents(year: 2026, month: 12, day: 10, hour: 23)))
        let s = try XCTUnwrap(SleepHistory.summarize([SleepSample(start: start, end: now, stage: .core)], night: night))
        XCTAssertEqual(s.asleep, 8 * 3600)
        XCTAssertNil(SleepHistory.summarize([], night: night))
        XCTAssertNil(SleepHistory.summarize([SleepSample(start: now, end: start, stage: .core)], night: night))
    }

    func testDaylightSavingAndIndependentInBed() throws {
        let c = try calendar()
        let spring = try XCTUnwrap(c.date(from: DateComponents(year: 2026, month: 3, day: 29, hour: 15)))
        let autumn = try XCTUnwrap(c.date(from: DateComponents(year: 2026, month: 10, day: 25, hour: 15)))
        let short = try XCTUnwrap(HealthReadWindow(now: spring, calendar: c).sleepNights.last)
        let long = try XCTUnwrap(HealthReadWindow(now: autumn, calendar: c).sleepNights.last)
        XCTAssertEqual(short.end.timeIntervalSince(short.start), 23 * 3600)
        XCTAssertEqual(long.end.timeIntervalSince(long.start), 25 * 3600)
        let s = try XCTUnwrap(SleepHistory.summarize([SleepSample(start: short.start, end: short.end, stage: .inBed)], night: short))
        XCTAssertEqual(s.inBed, 23 * 3600)
        XCTAssertEqual(s.asleep, 0)
        XCTAssertNil(SleepStage(healthKitValue: -999))
        XCTAssertEqual(SleepStage(healthKitValue: HKCategoryValueSleepAnalysis.asleepREM.rawValue), .rem)
    }
}
