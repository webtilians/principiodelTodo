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

    /// Cumulative activity metrics only; cardiac samples use separate discrete statistics.
    var dailyUnit: HKUnit? {
        switch self {
        case .steps: return .count()
        case .walkingDistance: return .meterUnit(with: .kilo)
        case .activeEnergy: return .kilocalorie()
        default: return nil
        }
    }

    var cardiacUnit: HKUnit? {
        switch self {
        case .heartRate: return HKUnit.count().unitDivided(by: .minute())
        case .heartRateVariability: return .secondUnit(with: .milli)
        default: return nil
        }
    }

    func display(_ value: Double?) -> String? {
        guard let value, value.isFinite, value >= 0 else { return nil }
        switch self {
        case .steps: return value.formatted(.number.precision(.fractionLength(0)))
        case .walkingDistance: return value.formatted(.number.precision(.fractionLength(0...2))) + " km"
        case .activeEnergy: return value.formatted(.number.precision(.fractionLength(0))) + " kcal"
        case .heartRate:
            return value > 0 ? value.formatted(.number.precision(.fractionLength(0...1))) + " lpm" : nil
        case .heartRateVariability:
            return value.formatted(.number.precision(.fractionLength(0...1))) + " ms"
        default: return nil
        }
    }
}

struct HealthActivityDay: Identifiable, Equatable {
    let start: Date
    let nextStart: Date
    let label: String
    let partial: Bool
    var id: Date { start }
}

struct HealthDayValue: Identifiable, Equatable {
    let day: HealthActivityDay
    let value: Double?
    var id: Date { day.start }
}

/// Descriptive statistics of the visible samples, not continuous monitoring.
struct HealthCardiacStats: Equatable {
    let minimum: Double
    let average: Double
    let maximum: Double

    init?(minimum: Double, average: Double, maximum: Double) {
        guard minimum.isFinite, average.isFinite, maximum.isFinite,
              minimum >= 0, minimum <= average, average <= maximum else { return nil }
        self.minimum = minimum
        self.average = average
        self.maximum = maximum
    }
}

struct HealthCardiacDay: Identifiable, Equatable {
    let day: HealthActivityDay
    let statistics: HealthCardiacStats?
    var id: Date { day.start }
}

struct HealthReadWindow: Equatable {
    let todayStart: Date
    let recentStart: Date
    let end: Date
    let calendar: Calendar
    let days: [HealthActivityDay]

    /// Today and six preceding civil dates in the captured calendar/timezone, not 168 fixed hours.
    init(now: Date, calendar: Calendar = .current) {
        let start = calendar.startOfDay(for: now)
        todayStart = start
        recentStart = calendar.date(byAdding: .day, value: -6, to: start) ?? start
        end = now
        self.calendar = calendar
        let formatter = DateFormatter()
        formatter.calendar = calendar
        formatter.timeZone = calendar.timeZone
        formatter.dateStyle = .medium
        days = (-6...0).compactMap { offset in
            guard let day = calendar.date(byAdding: .day, value: offset, to: start),
                  let next = calendar.date(byAdding: .day, value: 1, to: day),
                  day < next else { return nil }
            return HealthActivityDay(start: day, nextStart: next, label: formatter.string(from: day),
                                     partial: offset == 0)
        }
    }

    /// Keep a full calendar with explicit gaps. Missing/invalid values are not zero.
    func history(_ values: [Date: Double]) -> [HealthDayValue] {
        days.map { day in
            let candidate = values[day.start]
            let valid = candidate.flatMap { value in
                value.isFinite && value >= 0 ? value : nil
            }
            return HealthDayValue(day: day, value: valid)
        }
    }

    func cardiacHistory(_ values: [Date: HealthCardiacStats], metric: HealthMetric) -> [HealthCardiacDay] {
        guard metric.cardiacUnit != nil else { return [] }
        return days.map { day in
            var value = values[day.start]
            if metric == .heartRate, let stats = value, stats.minimum <= 0 { value = nil }
            return HealthCardiacDay(day: day, statistics: value)
        }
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
    let history: [HealthDayValue]
    let cardiac: [HealthCardiacDay]
    let sleep: [SleepNightResult]
    let workouts: [WorkoutEntry]
    let sourceFailed: Bool
    let totalFailed: Bool

    var today: String? { metric.display(history.last?.value) }
    var id: String { metric.rawValue }
}

/// All HealthKit calls stay in this local reader. No Sender, Outbox, Journal, storage or network.
@MainActor
protocol HealthReading {
    var available: Bool { get }
    func authorize(_ metrics: Set<HealthMetric>) async throws
    func sources(for metric: HealthMetric, window: HealthReadWindow) async throws -> [HealthSourceInfo]
    func dailyTotals(for metric: HealthMetric, window: HealthReadWindow) async throws -> [Date: Double]
    func cardiacStatistics(for metric: HealthMetric, window: HealthReadWindow) async throws -> [Date: HealthCardiacStats]
    func sleepSamples(window: HealthReadWindow) async throws -> [SleepSample]
    func workoutRecords(window: HealthReadWindow) async throws -> [WorkoutRecord]
}

private enum HealthReadError: Error { case unavailable, requestIncomplete, unexpectedInterval, tooManySamples }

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
        let lower = metric == .sleep ? (window.sleepNights.first?.start ?? window.recentStart) : window.recentStart
        let upper = metric == .sleep ? (window.sleepNights.last?.end ?? window.end) : window.end
        let options: HKQueryOptions = metric == .workouts ? .strictEndDate : []
        let predicate = HKQuery.predicateForSamples(withStart: lower, end: upper, options: options)
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKSourceQuery(sampleType: type, samplePredicate: predicate) { _, sources, error in
                if let error { continuation.resume(throwing: error); return }
                let mapped = (sources ?? []).map { HealthSourceInfo(name: $0.name, bundle: $0.bundleIdentifier) }
                continuation.resume(returning: mapped.sorted { $0.label < $1.label })
            }
            store.execute(query)
        }
    }

    func dailyTotals(for metric: HealthMetric, window: HealthReadWindow) async throws -> [Date: Double] {
        guard let type = metric.sampleType as? HKQuantityType, let unit = metric.dailyUnit else { return [:] }
        let predicate = HKQuery.predicateForSamples(withStart: window.recentStart, end: window.end,
                                                     options: .strictEndDate)
        var interval = DateComponents(day: 1)
        interval.calendar = window.calendar
        interval.timeZone = window.calendar.timeZone
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKStatisticsCollectionQuery(quantityType: type, quantitySamplePredicate: predicate,
                options: .cumulativeSum, anchorDate: window.todayStart, intervalComponents: interval)
            query.initialResultsHandler = { _, collection, error in
                if let error { continuation.resume(throwing: error); return }
                var totals: [Date: Double] = [:]
                for day in window.days where day.start < window.end {
                    guard let stat = collection?.statistics(for: day.start) else { continue }
                    // Do not assign a total to the wrong civil day, including on DST transitions.
                    guard stat.startDate == day.start, stat.endDate == day.nextStart else {
                        continuation.resume(throwing: HealthReadError.unexpectedInterval)
                        return
                    }
                    if let quantity = stat.sumQuantity() {
                        totals[day.start] = quantity.doubleValue(for: unit)
                    }
                }
                continuation.resume(returning: totals)
            }
            // One-shot query: no statisticsUpdateHandler, background delivery or observer.
            store.execute(query)
        }
    }

    func cardiacStatistics(for metric: HealthMetric, window: HealthReadWindow) async throws -> [Date: HealthCardiacStats] {
        guard let type = metric.sampleType as? HKQuantityType, let unit = metric.cardiacUnit else { return [:] }
        // Only completed samples wholly inside the requested period; no future readings.
        let predicate = HKQuery.predicateForSamples(withStart: window.recentStart, end: window.end,
                                                     options: [.strictStartDate, .strictEndDate])
        var interval = DateComponents(day: 1)
        interval.calendar = window.calendar
        interval.timeZone = window.calendar.timeZone
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKStatisticsCollectionQuery(quantityType: type, quantitySamplePredicate: predicate,
                options: [.discreteMin, .discreteAverage, .discreteMax], anchorDate: window.todayStart,
                intervalComponents: interval)
            query.initialResultsHandler = { _, collection, error in
                if let error { continuation.resume(throwing: error); return }
                var totals: [Date: HealthCardiacStats] = [:]
                for day in window.days where day.start < window.end {
                    guard let stat = collection?.statistics(for: day.start) else { continue }
                    guard stat.startDate == day.start, stat.endDate == day.nextStart else {
                        continuation.resume(throwing: HealthReadError.unexpectedInterval)
                        return
                    }
                    guard let minimum = stat.minimumQuantity()?.doubleValue(for: unit),
                          let average = stat.averageQuantity()?.doubleValue(for: unit),
                          let maximum = stat.maximumQuantity()?.doubleValue(for: unit),
                          let summary = HealthCardiacStats(minimum: minimum, average: average, maximum: maximum)
                    else { continue }
                    totals[day.start] = summary
                }
                continuation.resume(returning: totals)
            }
            store.execute(query)
        }
    }
    func sleepSamples(window: HealthReadWindow) async throws -> [SleepSample] {
        guard let type = HealthMetric.sleep.sampleType,
              let lower = window.sleepNights.first?.start,
              let upper = window.sleepNights.last?.end else { return [] }
        // Overlap, not strict start: a recording may cross the noon boundary.
        // Query is bounded; do not silently summarize a truncated set.
        let predicate = HKQuery.predicateForSamples(withStart: lower, end: upper, options: [])
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKSampleQuery(sampleType: type, predicate: predicate, limit: 10_001,
                                      sortDescriptors: nil) { _, results, error in
                if let error { continuation.resume(throwing: error); return }
                let samples = results ?? []
                guard samples.count <= 10_000 else {
                    continuation.resume(throwing: HealthReadError.tooManySamples)
                    return
                }
                let visible = samples.compactMap { sample -> SleepSample? in
                    guard let category = sample as? HKCategorySample,
                          let stage = SleepStage(healthKitValue: category.value),
                          category.endDate <= window.end else { return nil }
                    return SleepSample(start: category.startDate, end: category.endDate, stage: stage)
                }
                continuation.resume(returning: visible)
            }
            store.execute(query)
        }
    }
    func workoutRecords(window: HealthReadWindow) async throws -> [WorkoutRecord] {
        let predicate = HKQuery.predicateForSamples(withStart: window.recentStart, end: window.end,
                                                     options: .strictEndDate)
        return try await withCheckedThrowingContinuation { continuation in
            let query = HKSampleQuery(sampleType: HKObjectType.workoutType(), predicate: predicate,
                                      limit: 501, sortDescriptors: nil) { _, results, error in
                if let error { continuation.resume(throwing: error); return }
                let samples = results ?? []
                guard samples.count <= 500 else {
                    continuation.resume(throwing: HealthReadError.tooManySamples)
                    return
                }
                // Read only recorded workout summaries. No route, heart-rate or other sample queries.
                let visible = samples.compactMap { sample -> WorkoutRecord? in
                    guard let workout = sample as? HKWorkout else { return nil }
                    let source = workout.sourceRevision.source
                    // These workout-level quantities may be absent, even when the workout itself is visible.
                    return WorkoutRecord(id: workout.uuid, activity: workout.workoutActivityType.rawValue,
                        start: workout.startDate, end: workout.endDate, duration: workout.duration,
                        kilometers: workout.totalDistance?.doubleValue(for: .meterUnit(with: .kilo)),
                        activeKilocalories: workout.totalEnergyBurned?.doubleValue(for: .kilocalorie()),
                        source: HealthSourceInfo(name: source.name, bundle: source.bundleIdentifier))
                }
                continuation.resume(returning: visible)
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
            var history: [HealthDayValue] = []
            var cardiac: [HealthCardiacDay] = []
            var sleep: [SleepNightResult] = []
            var workouts: [WorkoutEntry] = []
            do { sources = try await reader.sources(for: metric, window: window) }
            catch { sourceFailed = true }
            guard generation == ticket, !Task.isCancelled else { return }
            if metric.dailyUnit != nil {
                do { history = window.history(try await reader.dailyTotals(for: metric, window: window)) }
                catch { totalFailed = true }
                guard generation == ticket, !Task.isCancelled else { return }
            } else if metric.cardiacUnit != nil {
                do {
                    let stats = try await reader.cardiacStatistics(for: metric, window: window)
                    guard generation == ticket, !Task.isCancelled else { return }
                    cardiac = window.cardiacHistory(stats, metric: metric)
                } catch { totalFailed = true }
                guard generation == ticket, !Task.isCancelled else { return }
            } else if metric == .sleep {
                do {
                    let samples = try await reader.sleepSamples(window: window)
                    guard generation == ticket, !Task.isCancelled else { return }
                    sleep = window.sleepNights.map { night in
                        SleepNightResult(night: night, summary: SleepHistory.summarize(samples, night: night))
                    }
                } catch { totalFailed = true }
                guard generation == ticket, !Task.isCancelled else { return }
            } else if metric == .workouts {
                do {
                    let records = try await reader.workoutRecords(window: window)
                    guard generation == ticket, !Task.isCancelled else { return }
                    workouts = WorkoutHistory.entries(records, window: window)
                } catch { totalFailed = true }
                guard generation == ticket, !Task.isCancelled else { return }
            }
            results.append(HealthMetricResult(metric: metric, sources: sources, history: history, cardiac: cardiac,
                                              sleep: sleep, workouts: workouts,
                                              sourceFailed: sourceFailed, totalFailed: totalFailed))
        }
        rows = results
        readAt = now
        status = "Consulta local terminada. Los permisos de lectura denegados y la falta de muestras pueden verse igual."
    }
}
