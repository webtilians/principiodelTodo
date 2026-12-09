import CoreLocation
import Foundation

struct TripSample: Codable, Equatable {
    let at: Int
    let lat: Double
    let lon: Double
    let accuracy: Int

    init?(_ location: CLLocation) {
        let c = location.coordinate
        guard CLLocationCoordinate2DIsValid(c), location.horizontalAccuracy.isFinite,
              (0...100).contains(location.horizontalAccuracy),
              location.timestamp.timeIntervalSince1970.isFinite,
              (0...4_000_000_000).contains(location.timestamp.timeIntervalSince1970) else { return nil }
        at = Int(location.timestamp.timeIntervalSince1970)
        lat = (c.latitude * 100_000).rounded() / 100_000
        lon = (c.longitude * 100_000).rounded() / 100_000
        accuracy = max(1, Int(location.horizontalAccuracy.rounded(.up)))
    }

    var json: JSONValue { .array([.int(at), .double(lat), .double(lon), .int(accuracy)]) }
}

/// GPS-2A contract. No interpolated locations, no invented samples after a process restart.
struct TripCapture: Codable, Equatable {
    static let maxSamples = 120
    static let maxDuration = 7200
    static let maxAge = 86400
    let id: String
    let clientID: String
    let deviceID: String
    let started: Int
    var ended: Int?
    private(set) var samples: [TripSample] = []
    private(set) var spacing = 10

    init(clientID: String, deviceID: String, started: Int, id: String = UUID().uuidString.lowercased()) {
        self.id = id
        self.clientID = clientID
        self.deviceID = deviceID
        self.started = started
    }

    @discardableResult
    mutating func add(_ sample: TripSample, now: Int) -> Bool {
        guard ended == nil, sample.at >= started, sample.at <= started + Self.maxDuration,
              sample.at <= now, now - sample.at <= 60,
              samples.last.map({ sample.at - $0.at >= spacing }) ?? true else { return false }
        if samples.count >= Self.maxSamples {
            // Decimate old points without inventing a position. Keep the newest previous observation.
            let last = samples.last!
            samples = samples.enumerated().filter { $0.offset.isMultiple(of: 2) }.map(\.element)
            if samples.last != last { samples.append(last) }
            spacing *= 2
        }
        samples.append(sample)
        return true
    }

    mutating func finish(at now: Int) {
        guard ended == nil else { return }
        ended = min(started + Self.maxDuration, max(started, samples.last?.at ?? started, now))
    }

    mutating func recoverInterrupted() {
        // A killed process supplies no evidence beyond the last observed position.
        finish(at: samples.last?.at ?? started)
    }

    func event(now: Int) -> DeviceEvent? {
        guard let ended, ended > started, ended <= now,
              ended - started <= Self.maxDuration, now - started < Self.maxAge,
              (2...Self.maxSamples).contains(samples.count) else { return nil }
        var event = DeviceEvent(capability: "phone.track", type: "completed",
                                from: Date(timeIntervalSince1970: Double(started)),
                                to: Date(timeIntervalSince1970: Double(ended)),
                                payload: ["samples": .array(samples.map(\.json))])
        event.event_id = id
        event.device_id = deviceID
        return event
    }
}
