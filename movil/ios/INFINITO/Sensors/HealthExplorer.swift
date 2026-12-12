import Foundation
import Combine
import HealthKit

/// The explorer's HealthKit reads (HEALTH-8, H8-2). Read only and local: no Sender, Outbox, Journal, file or network.
@MainActor
protocol HealthExploring {
    var available: Bool { get }
    /// The catalog's types this iPhone has (HealthCatalog.supported()).
    func supported() -> [HealthTypeInfo]
    func authorize(_ types: [HealthTypeInfo]) async throws
    /// The start of the newest sample that starts before `before` (any, if nil).
    func newestStart(_ type: HealthTypeInfo, before: Date?) async throws -> Date?
    /// The start of the oldest sample that starts at or after `from` (any, if nil).
    func oldestStart(_ type: HealthTypeInfo, from: Date?) async throws -> Date?
    /// The samples that overlap [from, to), oldest first, at most `limit`.
    func samples(_ type: HealthTypeInfo, from: Date, to: Date, limit: Int) async throws -> [HealthSampleRow]
    /// How many samples the type has, counted in batches; `progress` hears the count so far.
    func count(_ type: HealthTypeInfo, progress: @escaping (Int) -> Void) async throws -> Int
}

private enum HealthExploreError: Error { case unavailable, requestIncomplete }

@MainActor
final class LocalHealthExplorer: HealthExploring {
    static let countBatch = 5_000
    private let store = HKHealthStore()

    var available: Bool { HKHealthStore.isHealthDataAvailable() }

    func supported() -> [HealthTypeInfo] { HealthCatalog.supported() }

    func authorize(_ types: [HealthTypeInfo]) async throws {
        guard available else { throw HealthExploreError.unavailable }
        let read = Set<HKObjectType>(types.compactMap { $0.sampleType })
        guard !read.isEmpty else { throw HealthExploreError.unavailable }
        // A finished request means the sheet was handled, NOT that any type was granted: iOS never says which reads
        // were denied, so a type without samples may be denied or empty.
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            store.requestAuthorization(toShare: [], read: read) { success, error in
                if let error { continuation.resume(throwing: error) }
                else if success { continuation.resume() }
                else { continuation.resume(throwing: HealthExploreError.requestIncomplete) }
            }
        }
    }

    func newestStart(_ type: HealthTypeInfo, before: Date?) async throws -> Date? {
        let predicate = before.map { HKQuery.predicateForSamples(withStart: nil, end: $0, options: .strictStartDate) }
        return try await edge(type, predicate: predicate, newest: true)
    }

    func oldestStart(_ type: HealthTypeInfo, from: Date?) async throws -> Date? {
        let predicate = from.map { HKQuery.predicateForSamples(withStart: $0, end: nil, options: .strictStartDate) }
        return try await edge(type, predicate: predicate, newest: false)
    }

    private func edge(_ info: HealthTypeInfo, predicate: NSPredicate?, newest: Bool) async throws -> Date? {
        guard let type = info.sampleType else { throw HealthExploreError.unavailable }
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKSampleQuery(sampleType: type, predicate: predicate, limit: 1,
                sortDescriptors: [NSSortDescriptor(key: HKSampleSortIdentifierStartDate, ascending: !newest)]) {
                    _, samples, error in
                    if let error { continuation.resume(throwing: error); return }
                    continuation.resume(returning: samples?.first?.startDate)
                }
            store.execute(query)
        }
    }

    func samples(_ info: HealthTypeInfo, from: Date, to: Date, limit: Int) async throws -> [HealthSampleRow] {
        guard let type = info.sampleType else { throw HealthExploreError.unavailable }
        // Overlap, not strict: a night's sleep that started the day before is on this day too.
        let predicate = HKQuery.predicateForSamples(withStart: from, end: to, options: [])
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKSampleQuery(sampleType: type, predicate: predicate, limit: limit,
                sortDescriptors: [NSSortDescriptor(key: HKSampleSortIdentifierStartDate, ascending: true)]) {
                    _, samples, error in
                    if let error { continuation.resume(throwing: error); return }
                    continuation.resume(returning: (samples ?? []).compactMap { info.row($0) })
                }
            store.execute(query)
        }
    }

    func count(_ info: HealthTypeInfo, progress: @escaping (Int) -> Void) async throws -> Int {
        guard let type = info.sampleType else { throw HealthExploreError.unavailable }
        var anchor: HKQueryAnchor?
        var total = 0
        // One batch at a time, so a type with hundreds of thousands of samples never sits in memory whole.
        while true {
            try Task.checkCancellation()
            let start = anchor
            let (found, next): (Int, HKQueryAnchor?) = try await withCheckedThrowingContinuation { continuation in
                let query = HKAnchoredObjectQuery(type: type, predicate: nil, anchor: start,
                                                  limit: Self.countBatch) { _, samples, _, next, error in
                    if let error { continuation.resume(throwing: error); return }
                    continuation.resume(returning: (samples?.count ?? 0, next))
                }
                store.execute(query)
            }
            total += found
            progress(total)
            if found < Self.countBatch || next == nil { return total }
            anchor = next
        }
    }
}

/// What the explorer knows of one type: not looked at yet, no visible sample, the start of its newest, or a failure.
enum HealthTypeState: Equatable {
    case unknown, empty, failed
    case newest(Date)
}

/// A group of the explorer's list with the types in it that have samples.
struct HealthGroupRows: Identifiable {
    let group: HealthGroup
    let rows: [HealthTypeRow]
    var id: HealthGroup { group }
}

struct HealthTypeRow: Identifiable, Equatable {
    let info: HealthTypeInfo
    var state: HealthTypeState
    var id: String { info.id }

    var newest: Date? {
        if case .newest(let date) = state { return date }
        return nil
    }
}

/// The explorer's list: every type this iPhone has, and whether it holds samples. Nothing is kept: leaving the screen
/// or the app drops it.
@MainActor
final class HealthExplorer: ObservableObject {
    @Published private(set) var rows: [HealthTypeRow] = []
    @Published private(set) var busy = false
    @Published private(set) var looked = 0
    @Published private(set) var status: String?
    let reader: any HealthExploring
    private var generation = UUID()

    init(reader: any HealthExploring) { self.reader = reader }
    convenience init() { self.init(reader: LocalHealthExplorer()) }

    var available: Bool { reader.available }
    var withSamples: [HealthTypeRow] { rows.filter { $0.newest != nil } }
    var failed: [HealthTypeRow] { rows.filter { $0.state == .failed } }
    var withoutSamples: [HealthTypeRow] { rows.filter { $0.state == .empty } }

    /// The groups that have types with samples, in order.
    var groups: [HealthGroupRows] {
        let found = withSamples
        return HealthGroup.allCases.compactMap { group in
            let members = found.filter { $0.info.group == group }
            return members.isEmpty ? nil : HealthGroupRows(group: group, rows: members)
        }
    }

    func clear() {
        generation = UUID()
        busy = false
        rows = []
        looked = 0
        status = nil
    }

    /// Asks once to read every type, then looks for each type's newest sample.
    func scan() async {
        guard !busy, available else { return }
        clear()
        let ticket = generation
        let supported = reader.supported()
        let types = HealthGroup.allCases.flatMap { group in supported.filter { $0.group == group } }
        busy = true
        defer { if generation == ticket { busy = false } }
        do {
            try await reader.authorize(types)
        } catch {
            if generation == ticket { status = "No se pudo completar la solicitud de acceso a Salud." }
            return
        }
        guard generation == ticket, !Task.isCancelled else { return }
        rows = types.map { HealthTypeRow(info: $0, state: .unknown) }
        for index in rows.indices {
            let state: HealthTypeState
            do {
                state = try await reader.newestStart(rows[index].info, before: nil).map { HealthTypeState.newest($0) } ?? .empty
            } catch {
                state = .failed
            }
            guard generation == ticket, !Task.isCancelled else { return }
            rows[index].state = state
            looked = index + 1
        }
        status = "\(withSamples.count) de \(rows.count) tipos tienen muestras visibles. Un tipo sin muestras puede " +
            "estar vacío o sin permiso: iOS no dice qué lecturas se denegaron."
    }
}

/// One type's samples, a local day at a time, and how many it has in total.
@MainActor
final class HealthTypeExplorer: ObservableObject {
    static let pageSize = 200
    static let dayLimit = 20_000

    let info: HealthTypeInfo
    @Published private(set) var day: Date?
    @Published private(set) var samples: [HealthSampleRow] = []
    @Published private(set) var shown = HealthTypeExplorer.pageSize
    @Published private(set) var truncated = false
    @Published private(set) var busy = false
    @Published private(set) var started = false
    @Published private(set) var failed = false
    @Published private(set) var oldest: Date?
    @Published private(set) var newest: Date?
    @Published private(set) var previousDay: Date?
    @Published private(set) var nextDay: Date?
    @Published private(set) var counted: Int?
    @Published private(set) var counting: Int?
    @Published private(set) var countFailed = false
    let calendar: Calendar
    private let reader: any HealthExploring
    private var generation = UUID()
    private var countTask: Task<Void, Never>?

    init(info: HealthTypeInfo, reader: any HealthExploring, calendar: Calendar = .current) {
        self.info = info
        self.reader = reader
        self.calendar = calendar
    }

    var visible: ArraySlice<HealthSampleRow> { samples.prefix(shown) }
    var remaining: Int { max(0, samples.count - shown) }

    func clear() {
        generation = UUID()
        countTask?.cancel()
        countTask = nil
        day = nil
        samples = []
        shown = Self.pageSize
        truncated = false
        busy = false
        started = false
        failed = false
        oldest = nil
        newest = nil
        previousDay = nil
        nextDay = nil
        counted = nil
        counting = nil
        countFailed = false
    }

    /// Opens the day of the newest sample, and finds the oldest and the newest.
    func start() async {
        clear()
        let ticket = generation
        started = true
        busy = true
        do {
            let last = try await reader.newestStart(info, before: nil)
            let first = try await reader.oldestStart(info, from: nil)
            guard generation == ticket else { return }
            newest = last
            oldest = first
            busy = false
            if let last { await open(last) }
        } catch {
            guard generation == ticket else { return }
            busy = false
            failed = true
        }
    }

    /// Every sample of the local day that holds `date`, oldest first, and the nearest days before and after it that
    /// have samples.
    func open(_ date: Date) async {
        let start = calendar.startOfDay(for: date)
        guard let end = calendar.date(byAdding: .day, value: 1, to: start), start < end else { return }
        generation = UUID()
        let ticket = generation
        busy = true
        failed = false
        day = start
        samples = []
        shown = Self.pageSize
        truncated = false
        previousDay = nil
        nextDay = nil
        do {
            let found = try await reader.samples(info, from: start, to: end, limit: Self.dayLimit + 1)
            guard generation == ticket else { return }
            let ordered = found.sorted {
                if $0.start != $1.start { return $0.start < $1.start }
                if $0.end != $1.end { return $0.end < $1.end }
                return $0.id.uuidString < $1.id.uuidString
            }
            truncated = ordered.count > Self.dayLimit
            samples = Array(ordered.prefix(Self.dayLimit))
        } catch {
            guard generation == ticket else { return }
            failed = true
        }
        let before = try? await reader.newestStart(info, before: start)
        let after = try? await reader.oldestStart(info, from: end)
        guard generation == ticket else { return }
        previousDay = before.map { calendar.startOfDay(for: $0) }
        nextDay = after.map { calendar.startOfDay(for: $0) }
        busy = false
    }

    func older() async { if let previousDay { await open(previousDay) } }
    func newer() async { if let nextDay { await open(nextDay) } }
    func showMore() { shown = min(samples.count, shown + Self.pageSize) }

    /// Counts every sample of the type, a batch at a time; leaving the screen stops it.
    func countAll() {
        guard counting == nil, counted == nil else { return }
        counting = 0
        countFailed = false
        countTask = Task { [weak self] in
            guard let self else { return }
            do {
                let total = try await reader.count(info) { [weak self] sofar in self?.counting = sofar }
                guard !Task.isCancelled else { return }
                counted = total
            } catch {
                guard !Task.isCancelled else { return }
                countFailed = true
            }
            counting = nil
        }
    }

    func waitForCount() async { await countTask?.value }
}
