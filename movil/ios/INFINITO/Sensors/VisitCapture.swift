import CoreLocation
import CryptoKit
import Foundation

/// One completed CLVisit. The OS may report only arrival or only departure; neither is a complete visit.
struct VisitCapture {
    static let maxAge: TimeInterval = 7 * 86400

    static func event(arrival: Date, departure: Date, coordinate: CLLocationCoordinate2D,
                      accuracy: Double, enabledAt: Date, deviceID: String, now: Date) -> DeviceEvent? {
        guard arrival != .distantPast, departure != .distantFuture,
              arrival >= enabledAt, arrival >= now.addingTimeInterval(-maxAge),
              departure <= now, departure.timeIntervalSince(arrival) >= 60,
              CLLocationCoordinate2DIsValid(coordinate), accuracy.isFinite, (0...5000).contains(accuracy) else {
            return nil
        }
        let lat = (coordinate.latitude * 10_000).rounded() / 10_000
        let lon = (coordinate.longitude * 10_000).rounded() / 10_000
        var event = DeviceEvent(capability: "phone.visit", type: "completed", from: arrival, to: departure,
                                payload: ["lat": .double(lat), "lon": .double(lon),
                                          "accuracy": .int(max(1, Int(accuracy.rounded(.up))))])
        // Use UTC epoch seconds, not the current time zone or a changing accuracy estimate.
        let key = "visit-v1|\(deviceID)|\(Int(arrival.timeIntervalSince1970))|\(Int(departure.timeIntervalSince1970))"
        event.event_id = SHA256.hash(data: Data(key.utf8)).map { String(format: "%02x", $0) }.joined()
        event.device_id = deviceID
        return event
    }
}

struct VisitLedger: Codable, Equatable {
    let clientID: String
    let deviceID: String
    let enabledAt: Date
    var pending: [DeviceEvent] = []
    static let limit = 100

    mutating func add(_ event: DeviceEvent) -> Bool {
        guard pending.count < Self.limit, !pending.contains(where: { $0.id == event.id }) else { return false }
        pending.append(event)
        return true
    }

    mutating func prune(now: Date) -> Int {
        let old = pending.count
        let format = ISO8601DateFormatter()
        pending.removeAll {
            guard let date = format.date(from: $0.observed_from) else { return true }
            return now.timeIntervalSince(date) >= VisitCapture.maxAge
        }
        return old - pending.count
    }
}

struct VisitFile {
    let directory: URL

    init(directory: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("private-visits", isDirectory: true)) {
        self.directory = directory
    }

    private var file: URL { directory.appendingPathComponent("ledger.json") }

    func load() throws -> VisitLedger? {
        do { return try JSONDecoder().decode(VisitLedger.self, from: Data(contentsOf: file)) }
        catch let e as NSError where e.domain == NSCocoaErrorDomain &&
            (e.code == NSFileNoSuchFileError || e.code == NSFileReadNoSuchFileError) { return nil }
    }

    func save(_ ledger: VisitLedger) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var folder = directory
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try folder.setResourceValues(values)
        try JSONEncoder().encode(ledger).write(to: file,
            options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
    }

    func clear() throws {
        do { try FileManager.default.removeItem(at: file) }
        catch let e as NSError where e.domain == NSCocoaErrorDomain && e.code == NSFileNoSuchFileError {}
    }
}
