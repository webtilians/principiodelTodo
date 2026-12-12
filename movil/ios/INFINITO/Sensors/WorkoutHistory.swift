import Foundation
import HealthKit

struct WorkoutRecord: Identifiable, Equatable {
    let id: UUID
    let activity: UInt
    let start: Date
    let end: Date
    let duration: Double?
    let kilometers: Double?
    let activeKilocalories: Double?
    let source: HealthSourceInfo

    init(id: UUID, activity: UInt, start: Date, end: Date, duration: Double?,
         kilometers: Double?, activeKilocalories: Double?, source: HealthSourceInfo) {
        self.id = id
        self.activity = activity
        self.start = start
        self.end = end
        self.duration = Self.nonnegative(duration)
        self.kilometers = Self.nonnegative(kilometers)
        self.activeKilocalories = Self.nonnegative(activeKilocalories)
        self.source = source
    }

    private static func nonnegative(_ value: Double?) -> Double? {
        guard let value, value.isFinite, value >= 0 else { return nil }
        return value
    }

    var activityTitle: String { Self.title(activity) }

    /// A workout's activity in words (HKWorkoutActivityType's raw value).
    static func title(_ activity: UInt) -> String {
        switch HKWorkoutActivityType(rawValue: activity) {
        case .cycling: return "Ciclismo"
        case .walking: return "Caminata"
        case .running: return "Carrera"
        case .hiking: return "Senderismo"
        case .swimming: return "Natación"
        case .traditionalStrengthTraining: return "Fuerza"
        case .functionalStrengthTraining: return "Fuerza funcional"
        case .highIntensityIntervalTraining: return "Intervalos de alta intensidad"
        case .yoga: return "Yoga"
        case .rowing: return "Remo"
        case .soccer: return "Fútbol"
        case .tennis: return "Tenis"
        case .other: return "Otro entrenamiento"
        default: return "Entrenamiento (tipo \(activity))"
        }
    }
}

struct WorkoutEntry: Identifiable, Equatable {
    let record: WorkoutRecord
    let startLabel: String
    let endLabel: String
    let overlapsAnother: Bool
    var id: UUID { record.id }
}

enum WorkoutHistory {
    /// Completed sessions ending during the seven civil dates. A session crossing
    /// midnight is shown once, with its original interval and reported active duration.
    /// Identical UUIDs are deduplicated; possible duplicates with different UUIDs
    /// remain visible, marked by overlapping intervals. Never sum them.
    static func entries(_ records: [WorkoutRecord], window: HealthReadWindow) -> [WorkoutEntry] {
        let eligible = records.filter { record in
            record.start.timeIntervalSinceReferenceDate.isFinite &&
            record.end.timeIntervalSinceReferenceDate.isFinite &&
            record.start < record.end &&
            record.end > window.recentStart && record.end <= window.end
        }.sorted {
            if $0.start != $1.start { return $0.start < $1.start }
            if $0.end != $1.end { return $0.end < $1.end }
            return $0.id.uuidString < $1.id.uuidString
        }
        var seen = Set<UUID>()
        let unique = eligible.filter { seen.insert($0.id).inserted }
        // At most 500 records. Half-open intervals: touching endpoints aren't overlaps.
        let overlap = unique.map { item in
            unique.contains { other in
                item.id != other.id && item.start < other.end && other.start < item.end
            }
        }
        let formatter = DateFormatter()
        formatter.calendar = window.calendar
        formatter.timeZone = window.calendar.timeZone
        formatter.dateStyle = .medium
        formatter.timeStyle = .short
        return zip(unique, overlap).map { record, flag in
            WorkoutEntry(record: record, startLabel: formatter.string(from: record.start),
                         endLabel: formatter.string(from: record.end), overlapsAnother: flag)
        }.sorted {
            if $0.record.end != $1.record.end { return $0.record.end > $1.record.end }
            return $0.id.uuidString < $1.id.uuidString
        }
    }
}
