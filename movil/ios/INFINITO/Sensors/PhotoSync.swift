import Foundation

/// Only receipt hashes survive the screen. No images, GPS, local identifiers or OCR in the outbox.
struct PhotoReceipts {
    let directory: URL

    init(directory: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("private-photo-receipts", isDirectory: true)) {
        self.directory = directory
    }

    private func file(_ client: String) -> URL {
        directory.appendingPathComponent(PhotoEntry.digest(client) + ".json")
    }

    func load(_ client: String) throws -> Set<String> {
        do { return try JSONDecoder().decode(Set<String>.self, from: Data(contentsOf: file(client))) }
        catch let e as NSError where e.domain == NSCocoaErrorDomain && e.code == NSFileReadNoSuchFileError { return [] }
        catch { throw PhotoIssue.storage }
    }

    func save(_ ids: Set<String>, client: String) throws {
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            var folder = directory
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try folder.setResourceValues(values)
            try JSONEncoder().encode(ids).write(to: file(client), options: [.atomic, .completeFileProtection])
        } catch { throw PhotoIssue.storage }
    }

    func remove(_ client: String) throws {
        do { try FileManager.default.removeItem(at: file(client)) }
        catch let e as NSError where e.domain == NSCocoaErrorDomain && e.code == NSFileNoSuchFileError { return }
        catch { throw PhotoIssue.storage }
    }
}

struct PhotoProgress: Equatable, Sendable {
    var confirmed = 0
    var unchanged = 0
    var unavailable = 0
    var processed: Int { confirmed + unchanged + unavailable }

    var description: String {
        "\(confirmed) confirmadas · \(unchanged) ya enviadas · \(unavailable) sin fecha o no disponibles"
    }
}

/// What the photo history says when a sending ends before its last photo. The screen keeps it, so the person still
/// reads why after coming back to the app.
enum PhotoSendNotice {
    static let interrupted = "Envío detenido porque saliste de la app o de esta pantalla, o se bloqueó el iPhone. "
        + "Vuelve a sincronizar para continuar: lo ya confirmado no se repite."
    static let stopped = "Envío detenido. Vuelve a sincronizar para continuar: lo ya confirmado no se repite."

    /// The words for a sending that ended with this error. Once it was cancelled, the error is only the cancelling's
    /// echo (a request cut short reads as «no confirmation from the server»), so what was said when cancelling stays.
    static func after(_ error: Error, cancelled: Bool, said: String?) -> String {
        if cancelled || error is CancellationError { return said ?? stopped }
        return error.localizedDescription
    }
}

actor PhotoSync {
    static let shared = PhotoSync()
    private let receipts: PhotoReceipts
    private var running = false

    init(receipts: PhotoReceipts = PhotoReceipts()) { self.receipts = receipts }

    func signOut(client: String) throws { try receipts.remove(client) }

    /// The caller confirms one frozen selection. Never widen it after a change of Photos authorisation.
    func send(_ items: [PhotoEntry], client: String, share: PhotoSharing,
              validate: (PhotoEntry) async throws -> Void,
              current: () -> Bool, deliver: (DeviceEvent, String) async -> Sender.Outcome,
              progress: (PhotoProgress) async -> Void) async throws -> PhotoProgress {
        guard !running, current() else { throw PhotoIssue.session }
        guard items.count == 1 || (share.text.isEmpty && share.labels.isEmpty) else { throw PhotoIssue.refused }
        running = true
        defer { running = false }
        var seen = try receipts.load(client)
        var state = PhotoProgress()
        for item in items {
            try Task.checkCancellation()
            guard current() else { throw PhotoIssue.session }
            if !item.canSend {
                state.unavailable += 1
            } else if seen.contains(try item.fingerprint(client: client, share: share)) {
                state.unchanged += 1
            } else {
                try await validate(item)
                try Task.checkCancellation()
                guard current() else { throw PhotoIssue.session }
                let event = try item.event(client: client, share: share)
                switch await deliver(event, client) {
                case .saved:
                    guard current() else { throw PhotoIssue.session }
                    seen.insert(event.event_id)
                    // An enriched record also covers a later metadata-only pass.
                    seen.insert(try item.fingerprint(client: client, share: PhotoSharing()))
                    if share.location {
                        seen.insert(try item.fingerprint(client: client, share: PhotoSharing(location: true)))
                    }
                    try receipts.save(seen, client: client)
                    state.confirmed += 1
                case .waiting: throw PhotoIssue.offline
                case .signedOut: throw PhotoIssue.session
                case .refused: throw PhotoIssue.refused
                }
            }
            if state.processed % 40 == 0 || state.confirmed > 0 && state.processed < 40 {
                await progress(state)
            }
        }
        return state
    }
}
