import Foundation
import HealthKit

enum SleepStage: CaseIterable, Hashable {
    case inBed, awake, unspecified, core, deep, rem

    init?(healthKitValue: Int) {
        switch healthKitValue {
        case HKCategoryValueSleepAnalysis.inBed.rawValue: self = .inBed
        case HKCategoryValueSleepAnalysis.awake.rawValue: self = .awake
        case HKCategoryValueSleepAnalysis.asleepUnspecified.rawValue: self = .unspecified
        case HKCategoryValueSleepAnalysis.asleepCore.rawValue: self = .core
        case HKCategoryValueSleepAnalysis.asleepDeep.rawValue: self = .deep
        case HKCategoryValueSleepAnalysis.asleepREM.rawValue: self = .rem
        default: return nil
        }
    }
}

struct SleepSample: Equatable {
    let start: Date
    let end: Date
    let stage: SleepStage
}

struct SleepNight: Identifiable, Equatable {
    let day: HealthActivityDay
    let start: Date
    let end: Date
    let partial: Bool
    var id: Date { day.start }
}

struct SleepSummary: Equatable {
    var inBed: TimeInterval = 0
    var awake: TimeInterval = 0
    var unspecified: TimeInterval = 0
    var core: TimeInterval = 0
    var deep: TimeInterval = 0
    var rem: TimeInterval = 0
    var stageConflict: TimeInterval = 0
    var stateConflict: TimeInterval = 0

    var asleep: TimeInterval { unspecified + core + deep + rem + stageConflict }
    var hasEvidence: Bool { inBed + awake + asleep + stateConflict > 0 }
}

struct SleepNightResult: Identifiable, Equatable {
    let night: SleepNight
    let summary: SleepSummary?
    var id: Date { night.id }
}

extension HealthReadWindow {
    /// Noon-to-noon local windows, labelled by their ending civil date.
    /// This keeps a typical overnight recording together, and may include naps.
    var sleepNights: [SleepNight] {
        days.compactMap { day in
            guard let previous = calendar.date(byAdding: .day, value: -1, to: day.start),
                  let lower = calendar.date(bySettingHour: 12, minute: 0, second: 0, of: previous),
                  let upper = calendar.date(bySettingHour: 12, minute: 0, second: 0, of: day.start),
                  lower < upper, lower < end else { return nil }
            return SleepNight(day: day, start: lower, end: min(upper, end), partial: end < upper)
        }
    }
}

/// A sweep over endpoints, not a sum of overlapping recordings.
/// Unspecified asleep can coexist with a detailed stage. Conflicting detailed
/// stages are counted once as sleep of uncertain stage; awake/asleep conflicts
/// are separate and excluded from the recorded-asleep total. In-bed is independent.
enum SleepHistory {
    static func summarize(_ samples: [SleepSample], night: SleepNight) -> SleepSummary? {
        var endpoints: [Date: [SleepStage: Int]] = [:]
        for sample in samples {
            guard sample.start.timeIntervalSinceReferenceDate.isFinite,
                  sample.end.timeIntervalSinceReferenceDate.isFinite,
                  sample.start < sample.end else { continue }
            let start = max(sample.start, night.start)
            let end = min(sample.end, night.end)
            guard start < end else { continue }
            endpoints[start, default: [:]][sample.stage, default: 0] += 1
            endpoints[end, default: [:]][sample.stage, default: 0] -= 1
        }
        let times = endpoints.keys.sorted()
        var counts: [SleepStage: Int] = [:]
        var summary = SleepSummary()
        for (index, time) in times.enumerated() {
            for (stage, delta) in endpoints[time] ?? [:] {
                counts[stage, default: 0] += delta
            }
            guard index + 1 < times.count else { break }
            let duration = times[index + 1].timeIntervalSince(time)
            func active(_ stage: SleepStage) -> Bool { (counts[stage] ?? 0) > 0 }
            if active(.inBed) { summary.inBed += duration }
            let stages = [SleepStage.core, .deep, .rem].filter(active)
            let asleep = active(.unspecified) || !stages.isEmpty
            if asleep && active(.awake) {
                summary.stateConflict += duration
            } else if active(.awake) {
                summary.awake += duration
            } else if asleep {
                if stages.count > 1 { summary.stageConflict += duration }
                else if stages.first == .core { summary.core += duration }
                else if stages.first == .deep { summary.deep += duration }
                else if stages.first == .rem { summary.rem += duration }
                else { summary.unspecified += duration }
            }
        }
        return summary.hasEvidence ? summary : nil
    }
}
