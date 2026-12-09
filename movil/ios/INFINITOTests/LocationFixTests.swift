import CoreLocation
import XCTest
@testable import INFINITO

final class LocationFixTests: XCTestCase {
    private let now = Date(timeIntervalSince1970: 1_800_000_000)

    private func reading(lat: Double = 36.721234, lon: Double = -4.421267,
                         accuracy: Double = 12.2, age: Double = 0) -> CLLocation {
        CLLocation(coordinate: CLLocationCoordinate2D(latitude: lat, longitude: lon),
                   altitude: 0, horizontalAccuracy: accuracy, verticalAccuracy: -1,
                   timestamp: now.addingTimeInterval(-age))
    }

    func testOneObservedPlaceMatchesServerContract() throws {
        let fix = try XCTUnwrap(LocationFix(reading(age: 10), now: now))
        let event = fix.event()
        XCTAssertEqual(event.capability, "phone.place")
        XCTAssertEqual(event.type, "place")
        XCTAssertEqual(event.origin, "observed")
        XCTAssertEqual(event.observed_from, DeviceEvent.stamp(now.addingTimeInterval(-10)))
        XCTAssertEqual(event.observed_to, event.observed_from)
        XCTAssertEqual(event.payload, ["lat": .double(36.7212), "lon": .double(-4.4213),
                                       "accuracy": .double(13)])
        let decoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(event)) as? [String: Any]
        let payload = try XCTUnwrap(decoded?["payload"] as? [String: Double])
        XCTAssertEqual(payload["accuracy"], 13)
    }

    func testRejectsStaleFutureAndInvalidReadings() {
        for location in [reading(age: 61), reading(age: -6), reading(accuracy: -1),
                         reading(accuracy: .nan), reading(accuracy: 100_001),
                         reading(lat: 91), reading(lon: -181)] {
            XCTAssertNil(LocationFix(location, now: now))
        }
    }

    func testReducedAccuracyIsNotPretendedToBePrecise() throws {
        let fix = try XCTUnwrap(LocationFix(reading(accuracy: 5_000), now: now))
        XCTAssertEqual(fix.accuracy, 5_000)
    }

    func testOldSessionDoesNotAuthorizeLocation() {
        XCTAssertFalse(Config.hasCapability("phone.place", in: "infinito:device infinito:device:phone.motion"))
        XCTAssertFalse(Config.hasCapability("phone.place", in: "infinito:device infinito:device:phone.place.extra"))
        XCTAssertFalse(Config.hasCapability("phone.place", in: "infinito:device:phone.place"))
        XCTAssertTrue(Config.hasCapability("phone.place", in: Config.scope))
    }
}
