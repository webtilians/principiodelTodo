import Foundation
import Combine
import HealthKit

/// The only supported read types. No clinical records or writes.
enum HealthMetric: String, CaseIterable, Identifiable {
    case steps, walkingDistance, activeEnergy, heartRate, heartRateVariability, sleep, workouts

    var id: String { rawValue }

    var title: String {
        switch self {
        case .steps: return "Pasos"
        case .walkingDistance: return "Distancia andando o corriendo"
        case .activeEnergy: return "Energía activa"
        case .heartRate: return "Frecuencia cardíaca"
        case .heartRateVariability: return "Variabilidad cardíaca"
        case .sleep: return "Sueño"
        case .workouts: return "Entrenamientos"
        }
    }

    var sampleType: HKSampleType? {
        switch self {
        case .steps: return HKObjectType.quantityType(forIdentifier: .stepCount)
        case .walkingDistance: return HKObjectType.quantityType(forIdentifier: .distanceWalkingRunning)
        case .activeEnergy: return HKObjectType.quantityType(forIdentifier: .activeEnergyBurned)
        case .heartRate: return HKObjectType.quantityType(forIdentifier: .heartRate)
        case .heartRateVariability: return HKObjectType.quantityType(forIdentifier: .heartRateVariabilitySDNN)
        case .sleep: return HKObjectType.categoryType(forIdentifier: .sleepAnalysis)
        case .workouts: return HKObjectType.workoutType()
        }
    }

    /// The local activity preview is deliberately narrow; other metrics only show source availability.
    var todayUnit: HKUnit? {
        switch self {
        case .steps: return .count()
        case .walkingDistance: return .meterUnit(with: .kilo)
        default: return nil
        }
    }

    func display(_ value: Double?) -> String? {
        guard let value, value.isFinite, value >= 0 else { return nil }
        switch self {
        case .steps: return value.formatted(.number.precision(.fractionLength(0)))
        case .walkingDistance: return value.formatted(.number.precision(.fractionLength(0...2))) + " km"
        default: return nil
        }
    }
}

struct HealthReadWindow: Equatable {
    let todayStart: Date
    let recentStart: Date
    let end: Date

    /// Today and six preceding civil dates in the current calendar/timezone, not 168 fixed hours.
    init(now: Date, calendar: Calendar = .current) {
        todayStart = calendar.startOfDay(for: now)
        recentStart = calendar.date(byAdding: .day, value: -6, to: todayStart) ?? todayStart
        end = now
    }
}

struct HealthSourceInfo: Equatable, Hashable {
    let name: String
    let bundle: String

    var label: String { bundle.isEmpty ? name : "\(name) (\(bundle))" }
}

struct HealthMetricResult: Identifiable, Equatable {
    let metric: HealthMetric
    let sources: [HealthSourceInfo]
    let today: String?
    let sourceFailed: Bool
    let totalFailed: Bool

    var id: String { metric.rawValue }
}

/// All HealthKit calls stay in this local reader. No Sender, Outbox, Journal, storage or network.
@MainActor
protocol HealthReading {
    var available: Bool { get }
    func authorize(_ metrics: Set<HealthMetric>) async throws
    func sources(for metric: HealthMetric, window: HealthReadWindow) async throws -> [HealthSourceInfo]
    func today(for metric: HealthMetric, window: HealthReadWindow) async throws -> Double?
}

private enum HealthReadError: Error { case unavailable, requestIncomplete }

@MainActor
final class LocalHealthReader: HealthReading {
    private let store = HKHealthStore()
    var available: Bool { HKHealthStore.isHealthDataAvailable() }

    func authorize(_ metrics: Set<HealthMetric>) async throws {
        guard available else { throw HealthReadError.unavailable }
        let types = Set<HKObjectType>(metrics.compactMap { $0.sampleType })
        guard !types.isEmpty else { throw HealthReadError.unavailable }
        // A successful request means the sheet was handled, NOT that any read type was granted.
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            store.requestAuthorization(toShare: [], read: types) { success, error in
                if let error { continuation.resume(throwing: error) }
                else if success { continuation.resume() }
                else { continuation.resume(throwing: HealthReadError.requestIncomplete) }
            }
        }
    }

    func sources(for metric: HealthMetric, window: HealthReadWindow) async throws -> [HealthSourceInfo] {
        guard let type = metric.sampleType else { throw HealthReadError.unavailable }
        let predicate = HKQuery.predicateForSamples(withStart: window.recentStart, end: window.end, options: [])
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKSourceQuery(sampleType: type, samplePredicate: predicate) { _, sources, error in
                if let error { continuation.resume(throwing: error); return }
                let mapped = (sources ?? []).map { HealthSourceInfo(name: $0.name, bundle: $0.bundleIdentifier) }
                continuation.resume(returning: mapped.sorted { $0.label < $1.label })
            }
            store.execute(query)
        }
    }

    func today(for metric: HealthMetric, window: HealthReadWindow) async throws -> Double? {
        guard let type = metric.sampleType as? HKQuantityType, let unit = metric.todayUnit else { return nil }
        let predicate = HKQuery.predicateForSamples(withStart: window.todayStart, end: window.end,
                                                     options: .strictStartDate)
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKStatisticsQuery(quantityType: type, quantitySamplePredicate: predicate,
                                          options: .cumulativeSum) { _, statistics, error in
                if let error { continuation.resume(throwing: error); return }
                // HealthKit's aggregate, not a sum of per-source totals. No artificial zero.
                continuation.resume(returning: statistics?.sumQuantity()?.doubleValue(for: unit))
            }
            store.execute(query)
        }
    }
}

/// Ephemeral UI state. Clearing the view invalidates every outstanding read before it can repopulate it.
@MainActor
final class HealthInventory: ObservableObject {
    @Published var selection: Set<HealthMetric> = [] {
        didSet { if oldValue != selection { clear() } }
    }
    @Published private(set) var busy = false
    @Published private(set) var rows: [HealthMetricResult] = []
    @Published private(set) var status: String?
    @Published private(set) var readAt: Date?
    private let reader: any HealthReading
    private var generation = UUID()

    init(reader: any HealthReading) { self.reader = reader }
    convenience init() { self.init(reader: LocalHealthReader()) }

    var available: Bool { reader.available }

    func clear() {
        generation = UUID()
        busy = false
        rows = []
        status = nil
        readAt = nil
    }

    func read(now: Date = Date(), calendar: Calendar = .current) async {
        guard !busy, available, !selection.isEmpty else { return }
        clear()
        let ticket = generation
        let requested = selection
        let window = HealthReadWindow(now: now, calendar: calendar)
        busy = true
        defer { if generation == ticket { busy = false } }
        do {
            try await reader.authorize(requested)
        } catch {
            if generation == ticket { status = "No se pudo completar la solicitud de acceso a Salud." }
            return
        }
        guard generation == ticket, !Task.isCancelled else { return }
        var results: [HealthMetricResult] = []
        for metric in HealthMetric.allCases where requested.contains(metric) {
            var sources: [HealthSourceInfo] = []
            var sourceFailed = false
            var totalFailed = false
            var today: String?
            do { sources = try await reader.sources(for: metric, window: window) }
            catch { sourceFailed = true }
            guard generation == ticket, !Task.isCancelled else { return }
            if metric.todayUnit != nil {
                do { today = metric.display(try await reader.today(for: metric, window: window)) }
                catch { totalFailed = true }
                guard generation == ticket, !Task.isCancelled else { return }
            }
            results.append(HealthMetricResult(metric: metric, sources: sources, today: today,
                                              sourceFailed: sourceFailed, totalFailed: totalFailed))
        }
        rows = results
        readAt = now
        status = "Consulta local terminada. Los permisos de lectura denegados y la falta de muestras pueden verse igual."
    }
}
