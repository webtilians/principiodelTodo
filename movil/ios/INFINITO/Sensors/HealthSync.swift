import Combine
import Foundation
import HealthKit
import UIKit

// HEALTH-8, H8-3: every Apple Health sample this iPhone may read goes to the person's memory, in the background too.
// The server keeps the samples sealed by day and writes one memory a day (remote_device_health.py). Each type is read
// from its HealthKit anchor; the anchor moves on only once the server has the batch, so nothing is lost and a resend
// is harmless (the server keeps each HealthKit UUID once). Docs: docs/INFINITO_HEALTH8_FULL_SYNC_2026-12-12.md.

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

/// One phone.health "samples" event's payload, with the times it covers.
struct HealthBatch {
    let payload: [String: JSONValue]
    let from: Date
    let to: Date
    let count: Int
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
        return HealthBatch(payload: payload, from: from, to: to, count: samples.count)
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

@MainActor
final class LocalHealthChangeSource: HealthChangeSource {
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
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKAnchoredObjectQuery(type: type, predicate: nil, anchor: start, limit: limit) {
                _, samples, deleted, next, error in
                if let error {
                    let locked = (error as? HKError)?.code == .errorDatabaseInaccessible
                    let failure: Error = locked ? HealthSyncError.locked : error
                    continuation.resume(throwing: failure)
                    return
                }
                let found = samples ?? []
                let gone = deleted ?? []
                let saved = next.flatMap { try? NSKeyedArchiver.archivedData(withRootObject: $0,
                                                                              requiringSecureCoding: true) }
                continuation.resume(returning: HealthChanges(rows: found.compactMap { info.row($0) },
                                                             deleted: gone.map { $0.uuid.uuidString },
                                                             anchor: saved, more: found.count + gone.count >= limit))
            }
            store.execute(query)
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

/// What the iPhone remembers of the sending: each type's anchor, bound to the sign-in (a new one is a new folder on
/// the server, so everything goes again), and the samples still ahead. In a file of the app's own, protected until
/// the first unlock and out of the backups.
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

/// Sends Apple Health to the memory: all of it the first time, then what changes, when the app opens and whenever
/// HealthKit wakes it in the background. Off until the person turns it on; then it stays on.
@MainActor
final class HealthSync: ObservableObject {
    static let shared = HealthSync()
    static let enabledKey = "health_sync_on"
    static let chunk = 2_000
    static let backgroundChunk = 500
    static let backgroundTime: TimeInterval = 20
    static let maxSynced = 400

    @Published private(set) var enabled: Bool
    @Published private(set) var running = false
    @Published private(set) var status: String?
    @Published private(set) var sent = 0
    @Published private(set) var lastRun: Date?
    @Published private(set) var blocked: [String: String] = [:]
    @Published private(set) var pendingTypes = 0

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
                await self.run(only: [identifier], until: self.clock().addingTimeInterval(Self.backgroundTime))
                completion()
            }
        }
    }

    /// Turned on by the person: one read request for every type, then the whole history goes.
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
            _ = save(state)
        }
        enabled = true
        defaults.set(true, forKey: Self.enabledKey)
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
        status = "Envío de Apple Salud parado. Lo enviado sigue en tu memoria."
    }

    /// Signing out: a new sign-in is a new device on the server, so nothing of this one is kept.
    func signedOut() {
        disable()
        try? file.clear()
        sent = 0
        lastRun = nil
        blocked = [:]
        pendingTypes = 0
        status = nil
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
            signedOut()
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

    private enum Delivery {
        case ok(added: Int, changed: Bool)
        case stop(String)
        case refused(String)
    }

    private func deliver(_ info: HealthTypeInfo, _ samples: [HealthWireSample], deleted: [String]) async -> Delivery {
        var added = 0
        var changed = false
        func halt(_ outcome: Sender.Direct) -> Delivery? {
            switch outcome {
            case .ok: return nil
            case .later: return .stop("Sin conexión o servidor ocupado: el envío sigue más tarde.")
            case .signedOut: return .stop("Entra en INFINITO para seguir enviando Apple Salud.")
            case .refused(let why): return .refused(why)
            case .off(let why): return .stop(Self.off(why))
            }
        }
        for batch in HealthWire.batches(info, samples, tz: TimeZone.current.identifier) {
            let now = clock()
            let outcome = await transport.send(.health("samples", payload: batch.payload, from: batch.from,
                                                       to: min(batch.to, now)))
            if let stopped = halt(outcome) { return stopped }
            if case .ok(let answer) = outcome {
                added += answer["added"] ?? 0
                changed = changed || (answer["added"] ?? 0) > 0
            }
        }
        for payload in HealthWire.deletedPayloads(info, deleted) {
            let now = clock()
            let outcome = await transport.send(.health("deleted", payload: payload, from: now, to: now))
            if let stopped = halt(outcome) { return stopped }
            if case .ok(let answer) = outcome { changed = changed || (answer["deleted"] ?? 0) > 0 }
        }
        return .ok(added: added, changed: changed)
    }

    private static func off(_ why: String) -> String {
        "El servidor no acepta ahora Apple Salud de este iPhone (\(why)). Revisa la página Apps de INFINITO o sal y " +
            "vuelve a entrar."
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
        if state.clientID != who.clientID || state.deviceID != who.deviceID { state = fresh(who) }
        if state.blockedBuild != build {  // a new version of the app tries again what the server refused
            state.blocked = [:]
            state.blockedBuild = build
        }
        running = true
        defer { running = false }
        let before = state.sent
        let types = HealthCatalog.supported().filter { only?.contains($0.identifier) ?? true }
        var halted: String?
        let limit = until == nil ? Self.chunk : Self.backgroundChunk
        typeLoop: for info in types where state.blocked[info.identifier] == nil {
            while true {
                guard enabled else { break typeLoop }  // turned off, signed out or erasing
                if let until, clock() >= until {
                    halted = "Sigue en la próxima pasada."
                    break typeLoop
                }
                status = "Enviando \(info.title)…"
                let changes: HealthChanges
                do {
                    changes = try await source.changes(info, anchor: state.anchors[info.identifier], limit: limit)
                } catch HealthSyncError.locked {
                    halted = "Esperando a que desbloquees el iPhone: Salud no se puede leer bloqueado."
                    break typeLoop
                } catch {
                    // HealthKit will not read this type: it waits for the next version of the app or for the
                    // person to turn the sending on again, so the others are not held back.
                    state.blocked[info.identifier] = "Salud no deja leerlo (\(error.localizedDescription))."
                    _ = save(state)
                    continue typeLoop
                }
                var next = state
                let gone = Set(changes.deleted.map { $0.uppercased() })
                next.held.removeAll { $0.type == info.identifier && gone.contains($0.sample.uuid.uppercased()) }
                var due: [HealthWireSample] = []
                for row in changes.rows {
                    guard let wire = HealthWire.sample(row, kind: info.kind) else { continue }
                    if HealthWire.isDue(wire, now: clock()) {
                        due.append(wire)
                    } else if !next.held.contains(where: { $0.sample.uuid == wire.uuid }) {
                        next.held.append(HealthHeldSample(type: info.identifier, sample: wire))
                    }
                }
                switch await deliver(info, due, deleted: changes.deleted) {
                case .stop(let why):
                    halted = why
                    break typeLoop
                case .refused(let why):
                    state.blocked[info.identifier] = why
                    _ = save(state)
                    continue typeLoop
                case .ok(let added, let changed):
                    if let anchor = changes.anchor { next.anchors[info.identifier] = anchor }
                    if !changes.more { next.caughtUp.insert(info.identifier) }
                    next.sent += added
                    next.summariesDue = next.summariesDue || changed
                    guard save(next) else { halted = status; break typeLoop }
                    state = next
                }
                if !changes.more { break }
            }
        }
        guard enabled else { return }  // turned off meanwhile: what was confirmed is already saved
        if halted == nil { halted = await sendHeld(&state) }
        if halted == nil { halted = await summarize(&state) }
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
                state.blocked[info.identifier] = why
            case .ok(let added, let changed):
                let sentNow = Set(mine.map(\.uuid))
                state.held.removeAll { $0.type == info.identifier && sentNow.contains($0.sample.uuid) }
                state.sent += added
                state.summariesDue = state.summariesDue || changed
            }
            _ = save(state)
        }
        return nil
    }

    /// Once every type is caught up, the server writes the day summaries, a few at a time, while it says more wait.
    private func summarize(_ state: inout HealthSyncState) async -> String? {
        guard state.summariesDue, pendingTypes == 0 else { return nil }
        for _ in 0..<Self.maxSynced {
            let now = clock()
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
