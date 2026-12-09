import CoreLocation
import XCTest
@testable import INFINITO

final class TripCaptureTests: XCTestCase {
    let start = 1_800_000_000

    func sample(_ seconds: Int, accuracy: Double = 8) throws -> TripSample {
        try XCTUnwrap(TripSample(CLLocation(coordinate: .init(latitude: 36.72, longitude: -4.42),
                                            altitude: 0, horizontalAccuracy: accuracy,
                                            verticalAccuracy: -1,
                                            timestamp: Date(timeIntervalSince1970: Double(start + seconds)))))
    }

    func testBoundedAndOrderedSampling() throws {
        var trip = TripCapture(clientID: "client", deviceID: "device", started: start)
        for seconds in stride(from: 0, through: 7200, by: 10) {
            trip.add(try sample(seconds), now: start + seconds)
        }
        XCTAssertLessThanOrEqual(trip.samples.count, 120)
        XCTAssertEqual(trip.samples.first?.at, start)
        XCTAssertGreaterThan(trip.spacing, 10)
        for pair in zip(trip.samples, trip.samples.dropFirst()) {
            XCTAssertGreaterThanOrEqual(pair.1.at - pair.0.at, 2)
        }
        XCTAssertFalse(trip.add(try sample(7201), now: start + 7201))
    }

    func testRejectsOldFutureAndReorderedSamples() throws {
        var trip = TripCapture(clientID: "client", deviceID: "device", started: start)
        XCTAssertFalse(trip.add(try sample(-1), now: start))
        XCTAssertFalse(trip.add(try sample(10), now: start + 9))
        XCTAssertFalse(trip.add(try sample(0), now: start + 61))
        XCTAssertTrue(trip.add(try sample(10), now: start + 10))
        XCTAssertFalse(trip.add(try sample(9), now: start + 10))
        XCTAssertFalse(trip.add(try sample(11), now: start + 11))
    }

    func testServerContractAndStableEventID() throws {
        var trip = TripCapture(clientID: "client", deviceID: "device-001", started: start)
        trip.add(try sample(0), now: start)
        trip.add(try sample(20), now: start + 20)
        trip.finish(at: start + 30)
        let event = try XCTUnwrap(trip.event(now: start + 30))
        XCTAssertEqual(event.capability, "phone.track")
        XCTAssertEqual(event.type, "completed")
        XCTAssertEqual(event.origin, "observed")
        XCTAssertEqual(event.event_id, trip.id)
        XCTAssertEqual(event.device_id, trip.deviceID)
        let data = try JSONEncoder().encode(event)
        XCTAssertLessThan(data.count, 16 * 1024)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let payload = try XCTUnwrap(json["payload"] as? [String: Any])
        let samples = try XCTUnwrap(payload["samples"] as? [[Double]])
        XCTAssertEqual(samples[0], [Double(start), 36.72, -4.42, 8])
        XCTAssertEqual(trip.event(now: start + 40)?.event_id, event.event_id)
        XCTAssertNil(trip.event(now: start + 86400))
    }

    func testInterruptedRecoveryAndDurableRetry() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = TripFile(directory: dir)
        XCTAssertNil(try file.load())
        var trip = TripCapture(clientID: "client", deviceID: "device-001", started: start)
        trip.add(try sample(0), now: start)
        XCTAssertNil(trip.event(now: start + 30))
        trip.add(try sample(20), now: start + 20)
        try file.save(trip)
        var restored = try XCTUnwrap(file.load())
        restored.recoverInterrupted()
        XCTAssertEqual(restored.ended, start + 20)
        try file.save(restored)
        XCTAssertEqual(try file.load(), restored)
        XCTAssertEqual(restored.event(now: start + 300)?.event_id, trip.id)
        try file.clear()
        XCTAssertNil(try file.load())
    }

    func testOneSampleCannotBecomeATrip() throws {
        var trip = TripCapture(clientID: "client", deviceID: "device", started: start)
        trip.add(try sample(0), now: start)
        trip.finish(at: start + 30)
        XCTAssertNil(trip.event(now: start + 30))
        XCTAssertFalse(trip.add(try sample(40), now: start + 40))
    }
}
