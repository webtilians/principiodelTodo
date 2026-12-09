import Foundation

/// Exactly one trip, outside the generic queue. Atomic writes and an excluded directory
/// prevent backup copies of a live or waiting trip. Failure is surfaced, not silently ignored.
struct TripFile {
    let directory: URL

    init(directory: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("private-trip", isDirectory: true)) {
        self.directory = directory
    }

    private var file: URL { directory.appendingPathComponent("capture.json") }

    func load() throws -> TripCapture? {
        do { return try JSONDecoder().decode(TripCapture.self, from: Data(contentsOf: file)) }
        catch let error as NSError where error.domain == NSCocoaErrorDomain &&
             (error.code == NSFileNoSuchFileError || error.code == NSFileReadNoSuchFileError) { return nil }
    }

    func save(_ capture: TripCapture) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var folder = directory
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try folder.setResourceValues(values)
        try JSONEncoder().encode(capture).write(to: file,
            options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
    }

    func clear() throws {
        do { try FileManager.default.removeItem(at: file) }
        catch let error as NSError where error.domain == NSCocoaErrorDomain &&
             error.code == NSFileNoSuchFileError {}
    }
}
