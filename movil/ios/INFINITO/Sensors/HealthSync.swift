import Combine
import Foundation
import HealthKit
import UIKit

// HEALTH-8, H8-3: every Apple Health sample this iPhone may read goes to the person's memory, in the background too.
// The server keeps the samples sealed by day and writes one memory a day (remote_device_health.py). Each type is read
// from its HealthKit anchor; the anchor moves on only once the server has the batch, so nothing is lost and a resend
// is harmless (the server keeps each HealthKit UUID once). Once the person turns it on it keeps going by itself (H8-4):
// signing in again goes on where it was, what HealthKit says changed goes before any history still waiting, and a
// pass stopped by the lock goes on at the unlock. Docs: docs/INFINITO_HEALTH8_FULL_SYNC_2026-12-12.md.

/// One sample as the server takes it: [uuid, start, end, value, source(, numbers)], times in whole UTC seconds.
struct HealthWireSample: Codable, Equatable {
    let uuid: String
    let start: Int
    let end: Int
    let value: JSONValue
    let sourceName: String
    let sourceBundle: String
    let extras: [String: JSONValue]
}

/// A sample whose end is still ahead (a day's total written at its start): kept until it has happened.
struct HealthHeldSample: Codable, Equatable {
    let type: String
    let sample: HealthWireSample
}

/// One phone.health "samples" event's payload, with the times it covers and the samples in it.
struct HealthBatch {
    let payload: [String: JSONValue]
    let from: Date
    let to: Date
    let count: Int
    let samples: [HealthWireSample]
}

/// What the server checks (remote_device_health.read_samples and read_deleted), done on the iPhone first: a batch the
/// server refuses would stop its type for good.
enum HealthWire {
    static let minEpoch = 946_684_800  // 2000-01-01
    static let maxSpan = 7 * 86_400
    static let maxValue = 1e12
    static let maxSamples = 400
    static let maxSources = 16
    static let maxSourceText = 80
    static let maxDeleted = 300  // the server takes 1000, but the body is at most 16 KB
    static let estimateBudget = 13_500
    static let payloadLimit = 15_000

    /// A source's name as the server takes it: printable, one line, 1 to 80 characters.
    static func clean(_ text: String) -> String {
        var scalars = String.UnicodeScalarView()
        for scalar in text.unicodeScalars {
            switch scalar.properties.generalCategory {
            case .spaceSeparator, .lineSeparator, .paragraphSeparator: scalars.append(" ")
            case .control where scalar.properties.isWhitespace: scalars.append(" ")  // a line break or a tab
            case .control, .format, .surrogate, .privateUse, .unassigned: continue
            default: scalars.append(scalar)
            }
        }
        let words = String(scalars).split(separator: " ", omittingEmptySubsequences: true).joined(separator: " ")
        let short = String(String.UnicodeScalarView(words.unicodeScalars.prefix(maxSourceText)))
            .trimmingCharacters(in: .whitespaces)
        return short.isEmpty ? "?" : short
    }

    /// The sample as sent, or nil for one the server would never take: before 2000, longer than seven days, or a
    /// value that is not a finite number.
    static func sample(_ row: HealthSampleRow, kind: HealthKind) -> HealthWireSample? {
        let startTime = row.start.timeIntervalSince1970
        let endTime = row.end.timeIntervalSince1970
        guard startTime.isFinite, endTime.isFinite, row.value.isFinite, abs(row.value) <= maxValue else { return nil }
        let start = Int(startTime.rounded(.down))
        let end = max(start, Int(endTime.rounded(.down)))
        guard start >= minEpoch, end - start <= maxSpan else { return nil }
        let value: JSONValue
        switch kind {
        case .category, .workout:
            value = .int(Int(row.value.rounded()))
        case .cumulative, .discrete:
            let rounded = (row.value * 1_000_000).rounded() / 1_000_000
            value = rounded == rounded.rounded() ? .int(Int(rounded)) : .double(rounded)
        }
        var extras: [String: JSONValue] = [:]
        for (name, number) in row.extras where number.isFinite && abs(number) <= maxValue {
            extras[name] = .double((number * 1_000).rounded() / 1_000)
        }
        return HealthWireSample(uuid: row.id.uuidString, start: start, end: end, value: value,
                                sourceName: clean(row.source.name), sourceBundle: clean(row.source.bundle),
                                extras: extras)
    }

    /// Whether the sample has happened (its end is not ahead of now).
    static func isDue(_ sample: HealthWireSample, now: Date) -> Bool {
        sample.end <= Int(now.timeIntervalSince1970) + 60
    }

    private static func row(_ sample: HealthWireSample, source: Int) -> JSONValue {
        var parts: [JSONValue] = [.string(sample.uuid), .int(sample.start), .int(sample.end), sample.value,
                                  .int(source)]
        if !sample.extras.isEmpty { parts.append(.object(sample.extras)) }
        return .array(parts)
    }

    private static func length(_ value: JSONValue) -> Int {
        switch value {
        case .int(let number): return String(number).count
        case .double(let number): return String(number).count + 2
        default: return 24
        }
    }

    private static func estimate(_ sample: HealthWireSample) -> Int {
        var size = sample.uuid.count + 2 + String(sample.start).count + String(sample.end).count + length(sample.value) + 12
        for (name, value) in sample.extras { size += name.count + length(value) + 4 }
        return size
    }

    private static func sourceSize(_ name: String, _ bundle: String) -> Int {
        name.utf8.count * 2 + bundle.utf8.count * 2 + 8
    }

    /// The samples of one type in batches the server takes: at most 400 samples and 16 sources each, and a body under
    /// 16 KB. Every batch is checked by encoding it, and halved if it is still too large.
    static func batches(_ info: HealthTypeInfo, _ samples: [HealthWireSample], tz: String) -> [HealthBatch] {
        var batches: [HealthBatch] = []
        var current: [HealthWireSample] = []
        var sources: [String: Int] = [:]
        var size = 400
        func close() {
            if !current.isEmpty { batches.append(contentsOf: checked(info, current, tz: tz)) }
            current = []
            sources = [:]
            size = 400
        }
        for sample in samples {
            let key = sample.sourceName + "\u{0}" + sample.sourceBundle
            let fresh = sources[key] == nil
            let more = estimate(sample) + (fresh ? sourceSize(sample.sourceName, sample.sourceBundle) : 0)
            if current.count >= maxSamples || (fresh && sources.count >= maxSources) || size + more > estimateBudget {
                close()
            }
            if sources[key] == nil {
                sources[key] = sources.count
                size += sourceSize(sample.sourceName, sample.sourceBundle)
            }
            current.append(sample)
            size += estimate(sample)
        }
        close()
        return batches
    }

    private static func checked(_ info: HealthTypeInfo, _ samples: [HealthWireSample], tz: String) -> [HealthBatch] {
        let batch = make(info, samples, tz: tz)
        let bytes = (try? JSONEncoder().encode(batch.payload).count) ?? Int.max
        guard bytes > payloadLimit, samples.count > 1 else { return [batch] }
        let half = samples.count / 2
        return checked(info, Array(samples[..<half]), tz: tz) + checked(info, Array(samples[half...]), tz: tz)
    }

    static func make(_ info: HealthTypeInfo, _ samples: [HealthWireSample], tz: String) -> HealthBatch {
        var order: [String: Int] = [:]
        var sources: [JSONValue] = []
        var rows: [JSONValue] = []
        for sample in samples {
            let key = sample.sourceName + "\u{0}" + sample.sourceBundle
            let index: Int
            if let known = order[key] {
                index = known
            } else {
                index = sources.count
                order[key] = index
                sources.append(.array([.string(sample.sourceName), .string(sample.sourceBundle)]))
            }
            rows.append(row(sample, source: index))
        }
        var payload: [String: JSONValue] = ["type": .string(info.identifier), "kind": .string(info.kind.rawValue),
                                            "tz": .string(tz), "sources": .array(sources), "samples": .array(rows)]
        if let unit = info.unit { payload["unit"] = .string(unit) }
        let from = Date(timeIntervalSince1970: TimeInterval(samples.map(\.start).min() ?? 0))
        let to = Date(timeIntervalSince1970: TimeInterval(samples.map(\.end).max() ?? 0))
        return HealthBatch(payload: payload, from: from, to: to, count: samples.count, samples: samples)
    }

    /// The place in its batch of a sample the server will never take ("sample 3: …", remote_device_health.py): it is
    /// set aside and the rest go, so one bad sample does not stop its whole type.
    static func refusedSample(_ why: String) -> Int? {
        guard why.hasPrefix("sample "), let colon = why.firstIndex(of: ":") else { return nil }
        return Int(why[why.index(why.startIndex, offsetBy: 7)..<colon])
    }

    /// One type's deleted samples, a few hundred an event, each with its day unknown (null): the server looks for it.
    static func deletedPayloads(_ info: HealthTypeInfo, _ uuids: [String]) -> [[String: JSONValue]] {
        stride(from: 0, to: uuids.count, by: maxDeleted).map { start -> [String: JSONValue] in
            let chunk = uuids[start..<min(uuids.count, start + maxDeleted)]
            return ["type": .string(info.identifier),
                    "deleted": .array(chunk.map { .array([.string($0), .null]) })]
        }
    }
}

/// What HealthKit gave since an anchor: the samples added, the UUIDs deleted, the new anchor and whether more wait.
struct HealthChanges {
    let rows: [HealthSampleRow]
    let deleted: [String]
    let anchor: Data?
    let more: Bool
}

enum HealthSyncError: Error {
    /// The iPhone is locked: HealthKit's database is encrypted until it is unlocked.
    case locked
    case unavailable
    /// HealthKit did not answer in time: the next pass asks again, and the type is not set aside.
    case timedOut
}

/// Where HealthSync reads Apple Health, and how it hears that something changed.
@MainActor
protocol HealthChangeSource: AnyObject {
    var available: Bool { get }
    func authorize(_ types: [HealthTypeInfo]) async throws
    func changes(_ type: HealthTypeInfo, anchor: Data?, limit: Int) async throws -> HealthChanges
    /// Watches every type, in the background too; onChange gets the type and must call the completion when done.
    func observe(_ types: [HealthTypeInfo], onChange: @escaping (String, @escaping () -> Void) -> Void)
    func stopObserving()
}

/// How HealthSync reaches the server.
@MainActor
protocol HealthTransport {
    func send(_ event: DeviceEvent) async -> Sender.Direct
}

struct ServerHealthTransport: HealthTransport {
    func send(_ event: DeviceEvent) async -> Sender.Direct { await Sender.shared.sendDirect(event) }
}

/// A HealthKit read awaited once, whichever comes first: HealthKit's answer, on a queue of its own, or the time limit.
final class HealthAnswer: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<HealthChanges, Error>?

    init(_ continuation: CheckedContinuation<HealthChanges, Error>) {
        self.continuation = continuation
    }

    @discardableResult
    func finish(_ result: Result<HealthChanges, Error>) -> Bool {
        lock.lock()
        let waiting = continuation
        continuation = nil
        lock.unlock()
        guard let waiting else { return false }
        waiting.resume(with: result)
        return true
    }
}

@MainActor
final class LocalHealthChangeSource: HealthChangeSource {
    /// How long one HealthKit read may take: a read that never answers must not hold every later pass.
    static let readTime: TimeInterval = 60
    private let store = HKHealthStore()
    private var queries: [HKObserverQuery] = []

    var available: Bool { HKHealthStore.isHealthDataAvailable() }

    func authorize(_ types: [HealthTypeInfo]) async throws {
        let read = Set<HKObjectType>(types.compactMap { $0.sampleType })
        guard available, !read.isEmpty else { throw HealthSyncError.unavailable }
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            store.requestAuthorization(toShare: [], read: read) { _, error in
                if let error { continuation.resume(throwing: error) } else { continuation.resume() }
            }
        }
    }

    func changes(_ info: HealthTypeInfo, anchor: Data?, limit: Int) async throws -> HealthChanges {
        guard let type = info.sampleType else { throw HealthSyncError.unavailable }
        let start = anchor.flatMap { try? NSKeyedUnarchiver.unarchivedObject(ofClass: HKQueryAnchor.self, from: $0) }
        let store = self.store
        let wait = Self.readTime
        return try await withCheckedThrowingContinuation { continuation in
            let answer = HealthAnswer(continuation)
            let query = HKAnchoredObjectQuery(type: type, predicate: nil, anchor: start, limit: limit) {
                _, samples, deleted, next, error in
                if let error {
                    let locked = (error as? HKError)?.code == .errorDatabaseInaccessible
                    let failure: Error = locked ? HealthSyncError.locked : error
                    answer.finish(.failure(failure))
                    return
                }
                let found = samples ?? []
                let gone = deleted ?? []
                let saved = next.flatMap { try? NSKeyedArchiver.archivedData(withRootObject: $0,
                                                                              requiringSecureCoding: true) }
                answer.finish(.success(HealthChanges(rows: found.compactMap { info.row($0) },
                                                     deleted: gone.map { $0.uuid.uuidString },
                                                     anchor: saved, more: found.count + gone.count >= limit)))
            }
            store.execute(query)
            DispatchQueue.main.asyncAfter(deadline: .now() + wait) {
                if answer.finish(.failure(HealthSyncError.timedOut)) { store.stop(query) }
            }
        }
    }

    func observe(_ types: [HealthTypeInfo], onChange: @escaping (String, @escaping () -> Void) -> Void) {
        queries.forEach { store.stop($0) }
        queries = []
        for info in types {
            guard let type = info.sampleType else { continue }
            let identifier = info.identifier
            let query = HKObserverQuery(sampleType: type, predicate: nil) { _, completion, error in
                if error != nil { completion(); return }
                Task { @MainActor in Self.answer(identifier, completion, onChange) }
            }
            store.execute(query)
            queries.append(query)
            // As soon as iOS allows (HEALTH-8, D4): iOS itself holds some types, such as steps, to once an hour.
            store.enableBackgroundDelivery(for: type, frequency: .immediate) { _, _ in }
        }
    }

    /// HealthKit stops waking an app that does not answer: the answer goes when the pass ends, or after 25 seconds
    /// whatever happens, inside the time iOS gives a background task.
    private static func answer(_ identifier: String, _ completion: @escaping () -> Void,
                               _ onChange: @escaping (String, @escaping () -> Void) -> Void) {
        let done = HealthOnce()
        let task = UIApplication.shared.beginBackgroundTask(withName: "health-sync") {
            MainActor.assumeIsolated { done.fire() }
        }
        done.set {
            completion()
            if task != .invalid { UIApplication.shared.endBackgroundTask(task) }
        }
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 25_000_000_000)
            done.fire()
        }
        onChange(identifier) { done.fire() }
    }

    func stopObserving() {
        queries.forEach { store.stop($0) }
        queries = []
        store.disableAllBackgroundDelivery { _, _ in }
    }
}

/// A call made once, whichever comes first: the end of the pass, the time limit or iOS taking the time back. A fire
/// before the call is set makes it run as soon as it is set.
@MainActor
final class HealthOnce {
    private var call: (() -> Void)?
    private var fired = false

    func set(_ call: @escaping () -> Void) {
        if fired { call() } else { self.call = call }
    }

    func fire() {
        guard !fired else { return }
        fired = true
        let call = self.call
        self.call = nil
        call?()
    }
}

/// What the iPhone remembers of the sending: each type's anchor, bound to the sign-in, and the samples still ahead. In
/// a file of the app's own, protected until the first unlock and out of the backups. It outlives a sign-out: the next
/// sign-in asks the server to go on with this one's samples (adopt), so the history is neither sent again nor kept
/// twice. The fields after lastRun came with H8-4 and are optional, so a file an earlier version wrote still reads.
struct HealthSyncState: Codable, Equatable {
    var clientID: String
    var deviceID: String
    var anchors: [String: Data] = [:]
    var caughtUp: Set<String> = []
    var held: [HealthHeldSample] = []
    var blocked: [String: String] = [:]
    var blockedBuild = ""
    var sent = 0
    var summariesDue = false
    var lastRun: Date?
    /// When each type was set aside: it is tried again a day later, not only by the next version of the app.
    var blockedAt: [String: Date]?
    /// When the server last confirmed a batch, and the end of the newest sample it confirmed.
    var lastConfirmed: Date?
    var lastStored: Date?
    /// The end of the newest sample read from Apple Health that has already happened.
    var lastRead: Date?
    /// Samples the server named as ones it will never take, set aside so the rest of their type went on.
    var skipped: Int?
}

struct HealthSyncFile {
    let directory: URL

    init(directory: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("health-sync", isDirectory: true)) {
        self.directory = directory
    }

    private var file: URL { directory.appendingPathComponent("state.json") }

    func load() throws -> HealthSyncState? {
        do { return try JSONDecoder().decode(HealthSyncState.self, from: Data(contentsOf: file)) }
        catch let error as NSError where error.domain == NSCocoaErrorDomain &&
             (error.code == NSFileNoSuchFileError || error.code == NSFileReadNoSuchFileError) { return nil }
    }

    func save(_ state: HealthSyncState) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var folder = directory
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try folder.setResourceValues(values)
        try JSONEncoder().encode(state).write(to: file,
            options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
    }

    func clear() throws {
        do { try FileManager.default.removeItem(at: file) }
        catch let error as NSError where error.domain == NSCocoaErrorDomain && error.code == NSFileNoSuchFileError {}
    }
}

/// Sends Apple Health to the memory: all of it the first time, then what changes, when the app opens, whenever
/// HealthKit wakes it in the background, when iOS gives it a moment (HealthRefresh) and when the iPhone is unlocked
/// after a pass the lock stopped. Off until the person turns it on; then it stays on, also across signing out and in.
@MainActor
final class HealthSync: ObservableObject {
    static let shared = HealthSync()
    static let enabledKey = "health_sync_on"
    static let changedKey = "health_sync_changed"
    static let chunk = 2_000
    static let backgroundChunk = 500
    static let backgroundTime: TimeInterval = 20
    static let maxSynced = 400
    /// A type set aside (HealthKit or the server would not take it) is tried again after a day.
    static let retryBlocked: TimeInterval = 86_400

    @Published private(set) var enabled: Bool
    @Published private(set) var running = false
    @Published private(set) var status: String?
    @Published private(set) var sent = 0
    @Published private(set) var lastRun: Date?
    @Published private(set) var blocked: [String: String] = [:]
    @Published private(set) var pendingTypes = 0
    @Published private(set) var held = 0
    @Published private(set) var lastConfirmed: Date?
    @Published private(set) var lastStored: Date?
    @Published private(set) var lastRead: Date?
    @Published private(set) var skipped = 0

    private let source: any HealthChangeSource
    private let transport: any HealthTransport
    private let file: HealthSyncFile
    private let defaults: UserDefaults
    private let session: () -> (clientID: String, deviceID: String)?
    private let build: String
    private let clock: () -> Date
    private let journal: (String) -> Void
    private var chain: Task<Void, Never>?
    private var observing = false
    /// The types HealthKit said changed: they go before any history still waiting, even in the middle of a pass, and
    /// with the next pass of any kind. Kept in the defaults, so one whose turn ran out of time still goes after iOS
    /// closes the app and HealthKit opens it again for another type.
    private var urgent: Set<String> = [] {
        didSet { if urgent != oldValue { defaults.set(urgent.sorted(), forKey: Self.changedKey) } }
    }
    private var servingUrgent = false
    /// A pass stopped because the iPhone was locked: it goes on when it is unlocked.
    private var waitingUnlock = false
    /// The sign-in the person turned the sending on in, here and now: its memory gets Apple Health even if it is not
    /// the one the earlier sign-in sent to.
    private var chosen: String?

    init(source: any HealthChangeSource, transport: any HealthTransport, file: HealthSyncFile, defaults: UserDefaults,
         session: @escaping () -> (clientID: String, deviceID: String)?, build: String,
         clock: @escaping () -> Date = { Date() }, journal: @escaping (String) -> Void = { _ in }) {
        self.source = source
        self.transport = transport
        self.file = file
        self.defaults = defaults
        self.session = session
        self.build = build
        self.clock = clock
        self.journal = journal
        enabled = defaults.bool(forKey: Self.enabledKey)
        let known = Set(HealthCatalog.supported().map(\.identifier))
        urgent = Set(defaults.stringArray(forKey: Self.changedKey) ?? []).intersection(known)
        if let state = try? file.load() { publish(state) }
    }

    convenience init() {
        self.init(source: LocalHealthChangeSource(), transport: ServerHealthTransport(), file: HealthSyncFile(),
                  defaults: .standard,
                  session: {
                      guard let tokens = Auth.load(), Config.hasCapability("phone.health", in: tokens.scope) else {
                          return nil
                      }
                      return (tokens.clientID, Keychain.deviceID)
                  },
                  build: Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "",
                  journal: { Journal.add($0, ok: true) })
    }

    /// Registers the watch at launch, also when HealthKit opens the app in the background; or stops it.
    func start() {
        guard enabled, source.available, session() != nil else {
            if observing { source.stopObserving() }
            observing = false
            return
        }
        guard !observing else { return }
        observing = true
        source.observe(HealthCatalog.supported()) { [weak self] identifier, completion in
            Task { @MainActor [weak self] in
                guard let self else { return completion() }
                await self.changed(identifier, until: self.clock().addingTimeInterval(Self.backgroundTime))
                completion()
            }
        }
    }

    /// HealthKit says a type changed. It goes first: a pass already going serves it between two of its types (or two
    /// steps of a long history), and only if none is going does it get a pass of its own, which takes along every other
    /// type still waiting. One whose time runs out stays waiting for the next pass, whatever wakes it.
    func changed(_ identifier: String, until: Date) async {
        guard blocked[identifier] == nil else { return }  // set aside: tried again with the next pass after a day
        urgent.insert(identifier)
        while running, !servingUrgent, urgent.contains(identifier), clock() < until {
            try? await Task.sleep(nanoseconds: 200_000_000)
        }
        guard urgent.contains(identifier) else { return }
        await run(only: [identifier], until: until)
    }

    /// The iPhone was unlocked: a pass the lock stopped goes on.
    func unlocked() async {
        guard waitingUnlock else { return }
        waitingUnlock = false
        await run(only: nil, until: clock().addingTimeInterval(Self.backgroundTime))
    }

    /// Turned on by the person, once: one read request for every type, then the whole history goes. From then on it
    /// goes by itself, and only the person turns it off.
    func enable() async {
        guard session() != nil else {
            status = "Sal de INFINITO y vuelve a entrar para dar permiso de Apple Salud."
            return
        }
        do {
            try await source.authorize(HealthCatalog.supported())
        } catch {
            status = "No se pudo completar la solicitud de acceso a Salud."
            return
        }
        if var state = try? file.load(), !state.blocked.isEmpty {  // turning it on again tries every type again
            state.blocked = [:]
            state.blockedAt = nil
            _ = save(state)
        }
        enabled = true
        defaults.set(true, forKey: Self.enabledKey)
        chosen = session()?.clientID
        start()
        await run(only: nil)
    }

    /// Turned off: nothing more is read or sent. What was sent stays in the memory; the anchors stay, so turning it
    /// on again goes on where it stopped.
    func disable() {
        enabled = false
        defaults.set(false, forKey: Self.enabledKey)
        if observing { source.stopObserving() }
        observing = false
        urgent = []
        status = "Envío de Apple Salud parado. Lo enviado sigue en tu memoria."
    }

    /// Signing out: nothing is read or sent until the next sign-in. The person's choice stays on, and the state stays,
    /// so the next sign-in goes on where this one was (adopt) without asking anything again.
    func signedOut() {
        if observing { source.stopObserving() }
        observing = false
        urgent = []
        status = enabled ? "Has salido: el envío de Apple Salud sigue solo cuando vuelvas a entrar." : nil
    }

    /// Erases from the memory everything this iPhone sent (its samples and its day summaries). The sending stops first,
    /// and the pass going ends, so nothing arrives after the erase; it stays off even if the erase fails.
    @discardableResult
    func erase() async -> Bool {
        guard session() != nil else { return false }
        disable()
        await chain?.value
        let now = clock()
        switch await transport.send(.health("erase", payload: [:], from: now, to: now)) {
        case .ok(let answer):
            forgetLocal()
            let forgotten = answer["forgotten"] ?? 0
            status = "Borrado de tu memoria lo enviado de Apple Salud (\(forgotten) resúmenes diarios). Envío parado."
            return true
        case .later:
            status = "Sin conexión: no se ha borrado nada. Inténtalo más tarde; el envío queda parado."
        case .signedOut:
            status = "Entra en INFINITO para borrar lo enviado."
        case .refused(let why), .off(let why):
            status = "El servidor no lo ha borrado: \(why)"
        }
        return false
    }

    /// After an erase nothing of the sending is kept on the iPhone: turning it on again sends everything again.
    private func forgetLocal() {
        try? file.clear()
        sent = 0
        lastRun = nil
        blocked = [:]
        pendingTypes = 0
        held = 0
        lastConfirmed = nil
        lastStored = nil
        lastRead = nil
        skipped = 0
        status = nil
    }

    /// One pass over every type (only, if given), after the pass already going. In the background it ends by until,
    /// in smaller steps: what is left goes in the next one.
    func run(only: Set<String>?, until: Date? = nil) async {
        let previous = chain
        let task = Task { @MainActor [weak self] in
            await previous?.value
            await self?.pass(only: only, until: until)
        }
        chain = task
        await task.value
    }

    private func fresh(_ who: (clientID: String, deviceID: String)) -> HealthSyncState {
        HealthSyncState(clientID: who.clientID, deviceID: who.deviceID, blockedBuild: build)
    }

    private func publish(_ state: HealthSyncState) {
        sent = state.sent
        lastRun = state.lastRun
        blocked = state.blocked
        held = state.held.count
        lastConfirmed = state.lastConfirmed
        lastStored = state.lastStored
        lastRead = state.lastRead
        skipped = state.skipped ?? 0
        pendingTypes = HealthCatalog.supported().filter {
            state.blocked[$0.identifier] == nil && !state.caughtUp.contains($0.identifier)
        }.count
    }

    private func save(_ state: HealthSyncState) -> Bool {
        do {
            try file.save(state)
            publish(state)
            return true
        } catch {
            status = "No se pudo guardar el estado del envío de Salud; se reintentará."
            return false
        }
    }

    private static func off(_ why: String) -> String {
        "El servidor no acepta ahora Apple Salud de este iPhone (\(why)). Revisa la página Apps de INFINITO o sal y " +
            "vuelve a entrar."
    }

    /// Why a send stopped the pass, or nil when it went or the server refused it (refused is the caller's).
    private static func halt(_ outcome: Sender.Direct) -> String? {
        switch outcome {
        case .ok, .refused: return nil
        case .later: return "Sin conexión o servidor ocupado: el envío sigue más tarde."
        case .signedOut: return "Entra en INFINITO para seguir enviando Apple Salud."
        case .off(let why): return off(why)
        }
    }

    /// A new sign-in (a new folder on the server): the server is asked to go on with the earlier sign-in's samples, so
    /// the history is neither sent again nor kept twice, and nothing is asked of the person. If the earlier sign-in
    /// was not this iPhone in this memory (another account, or it was disconnected on the Apps page), Apple Health
    /// does not go to this memory until the person turns the sending on here. Nil: no answer now, asked again later.
    private func adopt(_ earlier: HealthSyncState, _ who: (clientID: String, deviceID: String)) async -> HealthSyncState? {
        guard earlier.sent > 0 || !earlier.anchors.isEmpty else { return fresh(who) }
        let now = clock()
        let payload: [String: JSONValue] = ["client": .string(earlier.clientID), "device": .string(earlier.deviceID)]
        let outcome = await transport.send(.health("adopt", payload: payload, from: now, to: now))
        switch outcome {
        case .ok(let answer) where (answer["adopted"] ?? 0) == 1:
            var next = earlier
            next.clientID = who.clientID
            next.deviceID = who.deviceID
            guard save(next) else { return nil }
            journal("Apple Salud sigue donde iba con la nueva entrada: no se vuelve a enviar la historia.")
            return next
        case .ok(let answer) where (answer["known"] ?? 1) == 0:
            if chosen == who.clientID { return fresh(who) }  // turned on here by the person: this memory gets it
            disable()
            status = "Has entrado en otra memoria (o quitaste este iPhone en Apps): Apple Salud no se envía a esta " +
                "hasta que enciendas aquí el envío."
            return nil
        case .ok, .refused:  // a server without adopt says refused: everything goes again, as before
            return fresh(who)
        default:
            status = Self.halt(outcome)
            return nil
        }
    }

    private struct Delivered {
        var added = 0
        var changed = false
        var confirmed = false
        var skipped = 0
        var newest: Int?
    }

    private enum Delivery {
        case ok(Delivered)
        case stop(String)
        case refused(String)
    }

    /// One type's samples and deletions. A sample the server names as one it will never take is set aside and the
    /// rest of its batch goes again; a batch refused for any other reason says the type itself is refused.
    private func deliver(_ info: HealthTypeInfo, _ samples: [HealthWireSample], deleted: [String]) async -> Delivery {
        var result = Delivered()
        let tz = TimeZone.current.identifier
        for batch in HealthWire.batches(info, samples, tz: tz) {
            var left = batch.samples
            while !left.isEmpty {
                let sending = HealthWire.make(info, left, tz: tz)
                let outcome = await transport.send(.health("samples", payload: sending.payload, from: sending.from,
                                                           to: min(sending.to, clock())))
                if case .refused(let why) = outcome {
                    guard let index = HealthWire.refusedSample(why), left.indices.contains(index) else {
                        return .refused(why)
                    }
                    left.remove(at: index)
                    result.skipped += 1
                    continue
                }
                if let stopped = Self.halt(outcome) { return .stop(stopped) }
                if case .ok(let answer) = outcome {
                    let added = answer["added"] ?? 0
                    result.added += added
                    result.changed = result.changed || added > 0
                    result.confirmed = true
                    result.newest = max(result.newest ?? 0, left.map(\.end).max() ?? 0)
                }
                break
            }
        }
        for payload in HealthWire.deletedPayloads(info, deleted) {
            let now = clock()
            let outcome = await transport.send(.health("deleted", payload: payload, from: now, to: now))
            if case .refused(let why) = outcome { return .refused(why) }
            if let stopped = Self.halt(outcome) { return .stop(stopped) }
            if case .ok(let answer) = outcome {
                result.changed = result.changed || (answer["deleted"] ?? 0) > 0
                result.confirmed = true
            }
        }
        return .ok(result)
    }

    /// What the server confirmed, kept in the state.
    private func record(_ done: Delivered, in state: inout HealthSyncState) {
        state.sent += done.added
        state.summariesDue = state.summariesDue || done.changed
        if done.skipped > 0 { state.skipped = (state.skipped ?? 0) + done.skipped }
        if done.confirmed { state.lastConfirmed = clock() }
        if let newest = done.newest, newest > 0 {
            let stored = Date(timeIntervalSince1970: TimeInterval(newest))
            if stored > (state.lastStored ?? .distantPast) { state.lastStored = stored }
        }
    }

    private func setAside(_ info: HealthTypeInfo, _ why: String, in state: inout HealthSyncState) {
        state.blocked[info.identifier] = why
        var times = state.blockedAt ?? [:]
        times[info.identifier] = clock()
        state.blockedAt = times
        urgent.remove(info.identifier)
        _ = save(state)
    }

    private enum TypeEnd {
        case done
        /// The pass ends: why, or nil when the sending was turned off.
        case stop(String?)
    }

    /// One type, from its anchor up to now or until the pass must end. Between two steps of a history still being
    /// sent, the types HealthKit said changed meanwhile go first.
    private func send(_ info: HealthTypeInfo, _ state: inout HealthSyncState, limit: Int, until: Date?) async -> TypeEnd {
        while true {
            guard enabled else { return .stop(nil) }  // turned off, signed out or erasing
            if let until, clock() >= until { return .stop("Sigue en la próxima pasada.") }
            if !servingUrgent, !state.caughtUp.contains(info.identifier), !urgent.subtracting([info.identifier]).isEmpty {
                let end = await serveUrgent(&state, except: info.identifier, limit: limit, until: until)
                if case .stop(let why) = end { return .stop(why) }
            }
            status = "Enviando \(info.title)…"
            let changes: HealthChanges
            do {
                changes = try await source.changes(info, anchor: state.anchors[info.identifier], limit: limit)
            } catch HealthSyncError.locked {
                waitingUnlock = true
                return .stop("Esperando a que desbloquees el iPhone: Salud no se puede leer bloqueado.")
            } catch HealthSyncError.timedOut {
                return .stop("Salud tardó demasiado en responder; sigue en la próxima pasada.")
            } catch {
                // HealthKit will not read this type: it waits a day, or for the next version of the app, so the
                // others are not held back.
                setAside(info, "Salud no deja leerlo (\(error.localizedDescription)).", in: &state)
                return .done
            }
            var next = state
            let gone = Set(changes.deleted.map { $0.uppercased() })
            next.held.removeAll { $0.type == info.identifier && gone.contains($0.sample.uuid.uppercased()) }
            let now = clock()
            var due: [HealthWireSample] = []
            for row in changes.rows {
                guard let wire = HealthWire.sample(row, kind: info.kind) else { continue }
                if HealthWire.isDue(wire, now: now) {
                    due.append(wire)
                } else if !next.held.contains(where: { $0.sample.uuid == wire.uuid }) {
                    next.held.append(HealthHeldSample(type: info.identifier, sample: wire))
                }
            }
            if let newest = changes.rows.map(\.end).filter({ $0 <= now }).max(),
               newest > (next.lastRead ?? .distantPast) {
                next.lastRead = newest
            }
            switch await deliver(info, due, deleted: changes.deleted) {
            case .stop(let why):
                return .stop(why)
            case .refused(let why):
                setAside(info, why, in: &state)
                return .done
            case .ok(let done):
                if let anchor = changes.anchor { next.anchors[info.identifier] = anchor }
                if !changes.more { next.caughtUp.insert(info.identifier) }
                record(done, in: &next)
                guard save(next) else { return .stop(status) }
                state = next
            }
            if !changes.more {
                urgent.remove(info.identifier)
                return .done
            }
        }
    }

    /// The types HealthKit said changed, each up to now, in the middle of a pass.
    private func serveUrgent(_ state: inout HealthSyncState, except: String, limit: Int, until: Date?) async -> TypeEnd {
        servingUrgent = true
        defer { servingUrgent = false }
        for info in HealthCatalog.supported() where info.identifier != except && urgent.contains(info.identifier) {
            guard state.blocked[info.identifier] == nil else {
                urgent.remove(info.identifier)
                continue
            }
            let end = await send(info, &state, limit: limit, until: until)
            if case .stop(let why) = end { return .stop(why) }
        }
        return .done
    }

    private func pass(only: Set<String>?, until: Date?) async {
        guard enabled, source.available, let who = session() else { return }
        var state: HealthSyncState
        do {
            state = try file.load() ?? fresh(who)
        } catch {
            status = "No se pudo leer el estado del envío de Salud; se reintentará."
            return
        }
        running = true
        defer { running = false }
        if state.clientID != who.clientID || state.deviceID != who.deviceID {
            guard let adopted = await adopt(state, who) else { return }
            state = adopted
        }
        if state.blockedBuild != build {  // a new version of the app tries again what was set aside
            state.blocked = [:]
            state.blockedAt = nil
            state.blockedBuild = build
        }
        let now = clock()
        for (identifier, since) in state.blockedAt ?? [:] where now.timeIntervalSince(since) >= Self.retryBlocked {
            state.blocked[identifier] = nil  // a day later it is tried again
            state.blockedAt?[identifier] = nil
        }
        let before = state.sent
        // What HealthKit said changed first, then the types already up to date (a few new samples each), and last
        // the histories still being sent the first time, which may take long. A pass for one type also takes every
        // other type HealthKit named and that still waits: a source such as Salud de HUAWEI writes many types in the
        // same second, and HealthKit wakes the app for each but not again for one whose turn ran out of time.
        let catalog = HealthCatalog.supported()
        let wanted = only.map { $0.union(urgent) }
        let all = catalog.filter { wanted?.contains($0.identifier) ?? true }
        let ordered = all.filter { urgent.contains($0.identifier) }
            + all.filter { !urgent.contains($0.identifier) && state.caughtUp.contains($0.identifier) }
            + all.filter { !urgent.contains($0.identifier) && !state.caughtUp.contains($0.identifier) }
        var halted: String?
        var done: Set<String> = []
        let limit = until == nil ? Self.chunk : Self.backgroundChunk
        // A type HealthKit names while this pass goes is served next, before the rest of the list.
        while true {
            let open = Set(catalog.map(\.identifier).filter { !done.contains($0) && state.blocked[$0] == nil })
            let named = catalog.first { open.contains($0.identifier) && urgent.contains($0.identifier) }
            guard let info = named ?? ordered.first(where: { open.contains($0.identifier) }) else { break }
            done.insert(info.identifier)
            let end = await send(info, &state, limit: limit, until: until)
            if case .stop(let why) = end {
                halted = why
                break
            }
        }
        urgent.subtract(state.blocked.keys)
        guard enabled else { return }  // turned off meanwhile: what was confirmed is already saved
        if halted == nil { halted = await sendHeld(&state) }
        if halted == nil { halted = await summarize(&state, until: until) }
        state.lastRun = clock()
        _ = save(state)
        let added = state.sent - before
        if added > 0 { journal("Apple Salud: \(added.formatted()) muestras nuevas enviadas a tu memoria.") }
        if let halted {
            status = halted
        } else if pendingTypes > 0 {
            status = "Faltan \(pendingTypes) tipos por enviar la primera vez; sigue en la próxima pasada."
        } else {
            status = "Al día."
        }
    }

    /// The samples kept until they happened, now due.
    private func sendHeld(_ state: inout HealthSyncState) async -> String? {
        let now = clock()
        let due = state.held.filter { HealthWire.isDue($0.sample, now: now) }
        guard !due.isEmpty else { return nil }
        for info in HealthCatalog.supported() where state.blocked[info.identifier] == nil {
            let mine = due.filter { $0.type == info.identifier }.map(\.sample)
            guard !mine.isEmpty else { continue }
            switch await deliver(info, mine, deleted: []) {
            case .stop(let why):
                return why
            case .refused(let why):
                setAside(info, why, in: &state)
            case .ok(let done):
                let sentNow = Set(mine.map(\.uuid))
                state.held.removeAll { $0.type == info.identifier && sentNow.contains($0.sample.uuid) }
                record(done, in: &state)
            }
            _ = save(state)
        }
        return nil
    }

    /// Once every type is caught up, the server writes the day summaries, a few at a time, while it says more wait. In
    /// the background they go only while there is time: the samples matter more, and they wait for the next pass.
    private func summarize(_ state: inout HealthSyncState, until: Date?) async -> String? {
        guard state.summariesDue, pendingTypes == 0 else { return nil }
        for _ in 0..<Self.maxSynced {
            let now = clock()
            if let until, now >= until { return "Los resúmenes diarios siguen en la próxima pasada." }
            switch await transport.send(.health("synced", payload: [:], from: now, to: now)) {
            case .ok(let answer):
                if (answer["pending_days"] ?? 0) <= 0 {
                    state.summariesDue = false
                    _ = save(state)
                    return nil
                }
            case .later:
                return "Sin conexión o servidor ocupado: los resúmenes diarios siguen más tarde."
            case .signedOut:
                return "Entra en INFINITO para seguir enviando Apple Salud."
            case .refused(let why):
                state.summariesDue = false
                _ = save(state)
                return "El servidor no ha escrito los resúmenes: \(why)"
            case .off(let why):
                return Self.off(why)
            }
        }
        return nil
    }
}
