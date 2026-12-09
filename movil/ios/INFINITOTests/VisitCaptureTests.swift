import CoreLocation
import XCTest
@testable import INFINITO

final class VisitCaptureTests: XCTestCase {
    let now = Date(timeIntervalSince1970: 1_800_000_000)
    let coord = CLLocationCoordinate2D(latitude: 36.721234, longitude: -4.421267)

    func event(accuracy: Double = 25) -> DeviceEvent? {
        VisitCapture.event(arrival: now.addingTimeInterval(-3600), departure: now,
                           coordinate: coord, accuracy: accuracy, enabledAt: now.addingTimeInterval(-7200),
                           deviceID: "device-001", now: now)
    }

    func testCompletedVisitHasStableIDAndObservedContract() throws {
        let first = try XCTUnwrap(event())
        let second = try XCTUnwrap(event(accuracy: 30))
        XCTAssertEqual(first.event_id, second.event_id)
        XCTAssertEqual(first.event_id.count, 64)
        XCTAssertEqual(first.capability, "phone.visit")
        XCTAssertEqual(first.type, "completed")
        XCTAssertEqual(first.origin, "observed")
        XCTAssertEqual(first.device_id, "device-001")
        XCTAssertEqual(first.payload, ["lat": .double(36.7212), "lon": .double(-4.4213), "accuracy": .int(25)])
    }

    func testIncompleteOrUnconsentedVisitIsNotStored() {
        for (start, end, enabled) in [
            (Date.distantPast, now, now.addingTimeInterval(-7200)),
            (now.addingTimeInterval(-3600), Date.distantFuture, now.addingTimeInterval(-7200)),
            (now.addingTimeInterval(-3600), now, now.addingTimeInterval(-1800)),
            (now.addingTimeInterval(-30), now, now.addingTimeInterval(-7200)),
            (now.addingTimeInterval(-604801), now, now.addingTimeInterval(-700000)),
            (now.addingTimeInterval(-3600), now.addingTimeInterval(1), now.addingTimeInterval(-7200))
        ] {
            XCTAssertNil(VisitCapture.event(arrival: start, departure: end, coordinate: coord, accuracy: 10,
                                            enabledAt: enabled, deviceID: "device-001", now: now))
        }
        XCTAssertNil(event(accuracy: -1))
        XCTAssertNil(event(accuracy: 5001))
    }

    func testLedgerPersistsAndDoesNotDuplicatePendingEvents() throws {
        var ledger = VisitLedger(clientID: "client", deviceID: "device-001", enabledAt: now.addingTimeInterval(-7200))
        let first = try XCTUnwrap(event())
        XCTAssertTrue(ledger.add(first))
        XCTAssertFalse(ledger.add(first))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = VisitFile(directory: directory)
        try file.save(ledger)
        XCTAssertEqual(try file.load(), ledger)
        XCTAssertEqual(ledger.prune(now: now.addingTimeInterval(604800)), 1)
        try file.clear()
        XCTAssertNil(try file.load())
    }
}
