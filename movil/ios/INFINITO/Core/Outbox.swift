import Foundation

/// What could not be sent yet: kept in a file of the app's own, protected by iOS until the first unlock, and sent
/// again later with the same event_id. The server takes an event up to 7 days after it happened, so older ones go.
actor Outbox {
    static let shared = Outbox()
    static let most = 500
    static let maxAge: TimeInterval = 7 * 86400 - 3600

    struct Waiting: Codable {
        var event: DeviceEvent
        var queued: Date
    }

    private var waiting: [Waiting]?

    private var file: URL {
        let folder = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder.appendingPathComponent("outbox.json")
    }

    private func loaded() -> [Waiting] {
        if let waiting { return waiting }
        let read = (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode([Waiting].self, from: $0) } ?? []
        waiting = read
        return read
    }

    private func store(_ items: [Waiting]) {
        let now = Date()
        let kept = Array(items.filter { now.timeIntervalSince($0.queued) < Outbox.maxAge }.suffix(Outbox.most))
        waiting = kept
        if let data = try? JSONEncoder().encode(kept) {
            try? data.write(to: file, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
        }
    }

    func add(_ event: DeviceEvent) {
        var items = loaded()
        guard !items.contains(where: { $0.event.event_id == event.event_id }) else { return }
        items.append(Waiting(event: event, queued: Date()))
        store(items)
    }

    func remove(_ eventID: String) {
        store(loaded().filter { $0.event.event_id != eventID })
    }

    func all() -> [DeviceEvent] {
        loaded().map(\.event)
    }

    func count() -> Int {
        loaded().count
    }

    func clear() {
        store([])
    }
}
