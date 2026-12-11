import Foundation

/// A purely descriptive view of already-authorized results. It neither requests
/// more data nor infers wellbeing, diagnoses, causal relationships or recovery.
enum WellbeingValue: Equatable {
    case notSelected
    case failed
    case unavailable
    case recorded(Double)
    case workoutRecords(count: Int, overlapping: Int)

    var number: Double? {
        if case .recorded(let value) = self { return value }
        return nil
    }
}

struct WellbeingDay: Identifiable, Equatable {
    let day: HealthActivityDay
    let values: [HealthMetric: WellbeingValue]
    let sleepStateConflict: Bool
    var id: Date { day.start }
}

struct WellbeingAverage: Identifiable, Equatable {
    let metric: HealthMetric
    let average: Double?
    let observedDays: Int
    let expectedDays: Int
    var id: String { metric.rawValue }
}

struct WellbeingSummary: Equatable {
    let days: [WellbeingDay]
    let averages: [WellbeingAverage]

    static func build(results: [HealthMetricResult], window: HealthReadWindow) -> WellbeingSummary {
        // Retain every civil date, including gaps and today's partial day.
        // Match by captured date key rather than array index or current timezone.
        let days = window.days.map { day -> WellbeingDay in
            var values: [HealthMetric: WellbeingValue] = [:]
            var conflict = false
            for metric in HealthMetric.allCases {
                guard let row = results.first(where: { $0.metric == metric }) else {
                    values[metric] = .notSelected
                    continue
                }
                guard !row.totalFailed else {
                    values[metric] = .failed
                    continue
                }
                switch metric {
                case .steps, .walkingDistance, .activeEnergy:
                    values[metric] = recorded(row.history.first(where: { $0.id == day.id })?.value)
                case .heartRate, .heartRateVariability:
                    values[metric] = recorded(row.cardiac.first(where: { $0.id == day.id })?.statistics?.average,
                                              strictlyPositive: metric == .heartRate)
                case .sleep:
                    let summary = row.sleep.first(where: { $0.id == day.id })?.summary
                    conflict = (summary?.stateConflict ?? 0) > 0
                    // No observed asleep time is not evidence that the person slept zero hours.
                    // Exclude contradictory states from the descriptive aggregate.
                    values[metric] = conflict ? .unavailable : recorded(summary?.asleep, strictlyPositive: true)
                case .workouts:
                    // Count records, not unique activities. Ending date is half-open.
                    // Use the same query window; a session ending at midnight belongs to the new date.
                    let matches = row.workouts.filter {
                        $0.record.end >= day.start && $0.record.end < day.nextStart && $0.record.end <= window.end
                    }
                    values[metric] = matches.isEmpty ? .unavailable :
                        .workoutRecords(count: matches.count, overlapping: matches.filter(\.overlapsAnother).count)
                }
            }
            return WellbeingDay(day: day, values: values, sleepStateConflict: conflict)
        }
        let complete = days.filter { !$0.day.partial }
        let averages = HealthMetric.allCases.filter { metric in
            metric != .workouts && results.contains { $0.metric == metric }
        }.map { metric -> WellbeingAverage in
            let observed = complete.compactMap { $0.values[metric]?.number }
            // Divide each term before summing to avoid overflow on finite inputs.
            let mean = observed.isEmpty ? nil : observed.reduce(0.0) { $0 + $1 / Double(observed.count) }
            return WellbeingAverage(metric: metric, average: mean.flatMap { $0.isFinite ? $0 : nil },
                                    observedDays: observed.count, expectedDays: complete.count)
        }
        return WellbeingSummary(days: days, averages: averages)
    }

    private static func recorded(_ value: Double?, strictlyPositive: Bool = false) -> WellbeingValue {
        guard let value, value.isFinite, value >= 0, !strictlyPositive || value > 0 else {
            return .unavailable
        }
        return .recorded(value)
    }

    static func display(_ value: Double, metric: HealthMetric) -> String {
        if metric == .sleep {
            // Sleep duration is bounded by the original civil window; use floating
            // formatting rather than a potentially overflowing integer conversion.
            return (value / 3600).formatted(.number.precision(.fractionLength(0...2))) + " h"
        }
        return metric.display(value) ?? "Sin datos"
    }
}
