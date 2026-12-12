import XCTest
import simd
@testable import INFINITO

final class ShakeCounterTests: XCTestCase {
    /// Readings every 20 ms: a burst back and forth along x (four peaks, three turns: two shakes), then stillness.
    func testABackAndForthBurstIsTwoShakesAndEndsWhenStill() {
        var counter = ShakeCounter()
        var finished: ShakeCounter.Finished?
        let readings: [(Double, SIMD3<Double>)] = [
            (0.00, [2, 0, 0]), (0.02, [12, 0, 0]), (0.04, [0, 0, 0]), (0.12, [-12, 0, 0]), (0.14, [0, 0, 0]),
            (0.22, [12, 0, 0]), (0.24, [0, 0, 0]), (0.32, [-12, 0, 0]),
        ]
        for (time, value) in readings {
            XCTAssertNil(counter.feed(value, at: time))
        }
        var time = 0.34
        while finished == nil && time < 5 {
            finished = counter.feed([0, 0, 0], at: time)
            time += 0.02
        }
        XCTAssertEqual(finished?.shakes, 2)
        XCTAssertEqual(finished?.start ?? -1, 0, accuracy: 1e-9)
        XCTAssertEqual(finished?.seconds ?? -1, 0.34, accuracy: 1e-9)
        XCTAssertGreaterThanOrEqual(time, 0.34 + ShakeCounter.rest)
        XCTAssertNil(counter.episode)
    }

    func testANudgeIsNotAnEpisode() {
        var counter = ShakeCounter()
        XCTAssertNil(counter.feed([2, 0, 0], at: 0))
        var time = 0.02
        while time < 3 {
            XCTAssertNil(counter.feed([0, 0, 0], at: time))
            time += 0.02
        }
        XCTAssertNil(counter.episode)
    }

    func testMovingWithoutShakesForSecondsIsAnEpisodeWithNone() {
        var counter = ShakeCounter()
        var time = 0.0
        while time < 3 {
            XCTAssertNil(counter.feed([2, 1, 0], at: time))
            time += 0.02
        }
        var finished: ShakeCounter.Finished?
        while finished == nil && time < 10 {
            finished = counter.feed([0.1, 0, 0], at: time)
            time += 0.02
        }
        XCTAssertEqual(finished?.shakes, 0)
        XCTAssertEqual(finished?.seconds ?? 0, 3, accuracy: 0.05)
    }

    func testThePositionComesFromGravity() {
        XCTAssertEqual(ShakeCounter.position(gravity: [0, 0, -1]), "face_up")
        XCTAssertEqual(ShakeCounter.position(gravity: [0, 0, 1]), "face_down")
        XCTAssertEqual(ShakeCounter.position(gravity: [0, -1, 0]), "upright")
        XCTAssertEqual(ShakeCounter.position(gravity: [1, 0, 0]), "on_side")
        XCTAssertEqual(ShakeCounter.position(gravity: [0.5, 0.5, -0.7]), "tilted")
    }
}

final class DeviceEventTests: XCTestCase {
    private func json(_ event: DeviceEvent) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(event)) as? [String: Any])
    }

    /// The fields the server's read_envelope checks, with the names and values it expects.
    func testANoteIsTheV1EventTheServerReads() throws {
        let body = try json(DeviceEvent.note("Mañana llamo a Nacho"))
        XCTAssertEqual(body["v"] as? Int, 1)
        XCTAssertEqual(body["capability"] as? String, "note")
        XCTAssertEqual(body["type"] as? String, "text")
        XCTAssertEqual(body["origin"] as? String, "declared")
        XCTAssertEqual((body["payload"] as? [String: Any])?["text"] as? String, "Mañana llamo a Nacho")
        for field in ["event_id", "device_id"] {
            let id = try XCTUnwrap(body[field] as? String)
            XCTAssertNotNil(id.range(of: "^[A-Za-z0-9_-]{8,64}$", options: .regularExpression), field)
        }
        XCTAssertNil(body["id"])
    }

    func testANotificationSendsOnlyWhatItHas() throws {
        let body = try json(DeviceEvent.notification(app: "WhatsApp", title: "Ana", subtitle: "  ", text: nil))
        XCTAssertEqual(body["capability"] as? String, "phone.notifications")
        XCTAssertEqual(body["type"] as? String, "notification")
        XCTAssertEqual(body["origin"] as? String, "observed")
        XCTAssertEqual(body["observed_from"] as? String, body["observed_to"] as? String)
        let payload = try XCTUnwrap(body["payload"] as? [String: String])
        XCTAssertEqual(payload, ["app": "WhatsApp", "title": "Ana"])
    }

    func testAMotionEpisodeCarriesNumbers() throws {
        let start = Date(timeIntervalSince1970: 1_764_700_000)
        let body = try json(DeviceEvent.motion(shakes: 3, position: "face_up", from: start,
                                               to: start.addingTimeInterval(2)))
        let payload = try XCTUnwrap(body["payload"] as? [String: Any])
        XCTAssertEqual(payload["shakes"] as? Int, 3)
        XCTAssertEqual(payload["position"] as? String, "face_up")
    }

    /// ISO 8601 with the iPhone's own offset, which the server needs to say the person's hour.
    func testTimesCarryTheirOffset() {
        let moment = Date(timeIntervalSince1970: 1_764_700_000)  // 2025-12-02 18:26:40 UTC
        XCTAssertEqual(DeviceEvent.stamp(moment, in: TimeZone(identifier: "Europe/Madrid")!),
                       "2025-12-02T19:26:40+01:00")
        XCTAssertEqual(DeviceEvent.stamp(moment, in: TimeZone(identifier: "America/New_York")!),
                       "2025-12-02T13:26:40-05:00")
    }

    func testAnEventSurvivesTheOutboxFile() throws {
        let event = DeviceEvent.motion(shakes: 1, position: "tilted", from: Date(), to: Date())
        let back = try JSONDecoder().decode(DeviceEvent.self, from: JSONEncoder().encode(event))
        XCTAssertEqual(back, event)
    }
}

final class PKCETests: XCTestCase {
    /// RFC 7636, appendix B: the verifier made from its 32 octets, and the challenge it gives.
    func testTheChallengeIsTheRFCs() {
        XCTAssertEqual(PKCE.challenge(for: "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
                       "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM")
    }

    func testAVerifierIsLongEnoughAndURLSafe() {
        let verifier = PKCE.random(bytes: 48)
        XCTAssertGreaterThanOrEqual(verifier.count, 43)
        XCTAssertNotNil(verifier.range(of: "^[A-Za-z0-9_-]+$", options: .regularExpression))
    }

    func testTheScopeAsksOnlyForADevicesCapabilities() {
        XCTAssertEqual(Config.scope,
                       "infinito:device infinito:device:phone.motion infinito:device:note "
                       + "infinito:device:phone.notifications infinito:device:phone.place infinito:device:phone.track infinito:device:phone.visit "
                       + "infinito:device:phone.health infinito:device:phone.photos infinito:device:phone.visual infinito:device:phone.visual.request")
    }
}
