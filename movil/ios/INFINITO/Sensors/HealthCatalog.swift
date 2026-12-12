import Foundation
import HealthKit

/// How a type adds up over a day, as the server reads it (remote_device_health.KINDS): summed, averaged, a category's
/// value, or a workout.
enum HealthKind: String {
    case cumulative, discrete, category, workout

    var title: String {
        switch self {
        case .cumulative: return "Se suma por día"
        case .discrete: return "Medidas sueltas"
        case .category: return "Registros por categoría"
        case .workout: return "Sesiones"
        }
    }
}

/// The groups the explorer lists the types in, in this order.
enum HealthGroup: Int, CaseIterable, Comparable {
    case activity, workouts, mobility, heart, vitals, respiratory, body, sleep, nutrition, hearing, cycle, symptoms, other

    var title: String {
        switch self {
        case .activity: return "Actividad"
        case .workouts: return "Entrenamientos"
        case .mobility: return "Movilidad"
        case .heart: return "Corazón"
        case .vitals: return "Constantes vitales"
        case .respiratory: return "Respiración"
        case .body: return "Medidas corporales"
        case .sleep: return "Sueño"
        case .nutrition: return "Nutrición"
        case .hearing: return "Audición"
        case .cycle: return "Ciclo y salud reproductiva"
        case .symptoms: return "Síntomas"
        case .other: return "Otros datos"
        }
    }

    static func < (lhs: HealthGroup, rhs: HealthGroup) -> Bool { lhs.rawValue < rhs.rawValue }
}

/// One HealthKit type this app can read (HEALTH-8): every quantity and category type of the SDK that a third-party app
/// may read, and workouts. HealthKit gives no list of its own, so it is written here; a type newer than the iPhone's
/// iOS is left out when the app runs. Not here: clinical records, characteristics (birth date, sex, blood type), the
/// ECG trace, audiograms, medications and state of mind, which have their own APIs.
struct HealthTypeInfo: Identifiable, Hashable {
    let identifier: String
    let title: String
    let group: HealthGroup
    let kind: HealthKind
    /// The unit a value is read in and sent with: plain ASCII (remote_device_health.UNIT), never HealthKit's own text.
    let unit: String?
    /// HealthKit gives percentages from 0 to 1; the app shows and sends them from 0 to 100.
    let scale: Double
    /// The iOS version that brought the type.
    let since: Int
    /// What each value of a category type means.
    let labels: [Int: String]

    var id: String { identifier }

    /// The HealthKit type, or nil on an iOS that does not have it.
    var sampleType: HKSampleType? {
        guard ProcessInfo.processInfo.isOperatingSystemAtLeast(
            OperatingSystemVersion(majorVersion: since, minorVersion: 0, patchVersion: 0)) else { return nil }
        switch kind {
        case .workout:
            return HKObjectType.workoutType()
        case .category:
            return HKObjectType.categoryType(forIdentifier: HKCategoryTypeIdentifier(rawValue: identifier))
        case .cumulative, .discrete:
            return HKObjectType.quantityType(forIdentifier: HKQuantityTypeIdentifier(rawValue: identifier))
        }
    }

    var healthKitUnit: HKUnit? { unit.flatMap(HealthUnits.unit) }

    /// Whether this iPhone has the type and its values can be read in the catalog's unit: a value is never read in a
    /// unit HealthKit refuses, which would stop the app.
    var supported: Bool {
        guard let type = sampleType else { return false }
        guard kind == .cumulative || kind == .discrete else { return true }
        guard let quantity = type as? HKQuantityType, let unit = healthKitUnit else { return false }
        return quantity.is(compatibleWith: unit)
    }

    /// The unit as the screen shows it.
    var shownUnit: String {
        guard let unit else { return "" }
        if unit == "count/min" { return group == .heart ? "lpm" : "/min" }
        return HealthUnits.shown[unit] ?? unit
    }

    /// A sample's value and, for a workout, its numbers by name ("kcal", "m"); nil for a value HealthKit cannot give
    /// in this type's unit.
    func measure(_ sample: HKSample) -> (value: Double, extras: [String: Double])? {
        var extras: [String: Double] = [:]
        let value: Double
        switch sample {
        case let quantity as HKQuantitySample:
            guard let unit = healthKitUnit, quantity.quantity.is(compatibleWith: unit) else { return nil }
            value = quantity.quantity.doubleValue(for: unit) * scale
        case let category as HKCategorySample:
            value = Double(category.value)
        case let workout as HKWorkout:
            value = Double(workout.workoutActivityType.rawValue)
            if let energy = workout.totalEnergyBurned?.doubleValue(for: .kilocalorie()), energy.isFinite, energy >= 0 {
                extras["kcal"] = energy
            }
            if let distance = workout.totalDistance?.doubleValue(for: .meter()), distance.isFinite, distance >= 0 {
                extras["m"] = distance
            }
        default:
            return nil
        }
        guard value.isFinite else { return nil }
        return (value, extras)
    }

    /// One sample as the explorer lists it, with its source, its device and whether it was typed in by hand.
    func row(_ sample: HKSample) -> HealthSampleRow? {
        guard let measured = measure(sample) else { return nil }
        let source = sample.sourceRevision.source
        let device = [sample.device?.name, sample.device?.model]
            .compactMap { $0?.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        return HealthSampleRow(id: sample.uuid, start: sample.startDate, end: sample.endDate, value: measured.value,
                               extras: measured.extras,
                               source: HealthSourceInfo(name: source.name, bundle: source.bundleIdentifier),
                               device: device.isEmpty ? nil : device.joined(separator: " · "),
                               userEntered: HealthSampleRow.userEntered(sample.metadata))
    }

    /// A value in words: a number with its unit, what a category's value means, or a workout's activity and numbers.
    func describe(_ row: HealthSampleRow, locale: Locale = .current) -> String {
        switch kind {
        case .cumulative, .discrete:
            let number = row.value.formatted(.number.precision(.fractionLength(0...2)).locale(locale))
            return shownUnit.isEmpty ? number : "\(number) \(shownUnit)"
        case .category:
            let value = Int(row.value)
            return labels[value] ?? "Valor \(value)"
        case .workout:
            var parts = [WorkoutRecord.title(UInt(max(0, row.value)))]
            let minutes = Int((row.end.timeIntervalSince(row.start) / 60).rounded())
            if minutes > 0 { parts.append("\(minutes) min") }
            if let energy = row.extras["kcal"] {
                parts.append(energy.formatted(.number.precision(.fractionLength(0)).locale(locale)) + " kcal")
            }
            if let meters = row.extras["m"], meters > 0 {
                parts.append((meters / 1000).formatted(.number.precision(.fractionLength(0...2)).locale(locale)) + " km")
            }
            return parts.joined(separator: " · ")
        }
    }
}

/// One sample, read from HealthKit for the screen; nothing of it is kept.
struct HealthSampleRow: Identifiable, Equatable {
    let id: UUID
    let start: Date
    let end: Date
    let value: Double
    let extras: [String: Double]
    let source: HealthSourceInfo
    let device: String?
    let userEntered: Bool

    static func userEntered(_ metadata: [String: Any]?) -> Bool {
        (metadata?[HKMetadataKeyWasUserEntered] as? Bool) ?? false
    }
}

/// The catalog's units: built with HealthKit's own constructors, never parsed from text.
enum HealthUnits {
    static func unit(_ name: String) -> HKUnit? {
        switch name {
        case "count": return .count()
        case "count/min": return HKUnit.count().unitDivided(by: .minute())
        case "%": return .percent()
        case "m": return .meter()
        case "cm": return .meterUnit(with: .centi)
        case "kg": return .gramUnit(with: .kilo)
        case "g": return .gram()
        case "mg": return .gramUnit(with: .milli)
        case "mcg": return .gramUnit(with: .micro)
        case "kcal": return .kilocalorie()
        case "min": return .minute()
        case "ms": return .secondUnit(with: .milli)
        case "m/s": return HKUnit.meter().unitDivided(by: .second())
        case "W": return .watt()
        case "degC": return .degreeCelsius()
        case "mmHg": return .millimeterOfMercury()
        case "mg/dL": return HKUnit.gramUnit(with: .milli).unitDivided(by: .literUnit(with: .deci))
        case "L": return .liter()
        case "L/min": return HKUnit.liter().unitDivided(by: .minute())
        case "mL": return .literUnit(with: .milli)
        case "mL/(kg*min)":
            return HKUnit.literUnit(with: .milli).unitDivided(by: HKUnit.gramUnit(with: .kilo).unitMultiplied(by: .minute()))
        case "kcal/(kg*h)":
            return HKUnit.kilocalorie().unitDivided(by: HKUnit.gramUnit(with: .kilo).unitMultiplied(by: .hour()))
        case "uS": return .siemenUnit(with: .micro)
        case "IU": return .internationalUnit()
        case "dBASPL": return .decibelAWeightedSoundPressureLevel()
        case "effort":
            if #available(iOS 18.0, *) { return .appleEffortScore() }
            return nil
        default: return nil
        }
    }

    static let shown: [String: String] = [
        "count": "", "degC": "°C", "mcg": "µg", "uS": "µS", "IU": "UI", "dBASPL": "dB", "effort": "",
        "mL/(kg*min)": "mL/(kg·min)", "kcal/(kg*h)": "kcal/(kg·h)",
    ]
}

/// What the values of the category types mean (HKCategoryValue…).
private enum Labels {
    static let event = [0: "Registrado"]
    static let sleep = [0: "En la cama", 1: "Dormido (sin fase)", 2: "Despierto", 3: "Sueño central", 4: "Sueño profundo",
                        5: "Sueño REM"]
    static let stand = [0: "De pie", 1: "Sin ponerse de pie"]
    static let severity = [0: "Sin especificar", 1: "No presente", 2: "Leve", 3: "Moderado", 4: "Grave"]
    static let presence = [0: "Presente", 1: "No presente"]
    static let appetite = [0: "Sin especificar", 1: "Sin cambios", 2: "Menos apetito", 3: "Más apetito"]
    static let flow = [1: "Sin especificar", 2: "Ligero", 3: "Moderado", 4: "Abundante", 5: "Ninguno"]
    static let mucus = [1: "Seco", 2: "Pegajoso", 3: "Cremoso", 4: "Acuoso", 5: "Clara de huevo"]
    static let ovulation = [1: "Negativo", 2: "Pico de LH", 3: "Indeterminado", 4: "Pico de estrógenos"]
    static let test = [1: "Negativo", 2: "Positivo", 3: "Indeterminado"]
    static let contraceptive = [1: "Sin especificar", 2: "Implante", 3: "Inyección", 4: "DIU", 5: "Anillo vaginal",
                                6: "Oral", 7: "Parche"]
    static let steadiness = [1: "Baja", 2: "Muy baja", 3: "Baja de nuevo", 4: "Muy baja de nuevo"]
    static let sexual = [0: "Registrada"]
    static let cardio = [1: "Forma cardiorrespiratoria baja"]
    static let noise = [1: "Por encima del límite"]
}

enum HealthCatalog {
    private static func quantity(_ name: String, _ title: String, _ group: HealthGroup, _ kind: HealthKind,
                                 _ unit: String, since: Int = 8) -> HealthTypeInfo {
        HealthTypeInfo(identifier: "HKQuantityTypeIdentifier" + name, title: title, group: group, kind: kind,
                       unit: unit, scale: unit == "%" ? 100 : 1, since: since, labels: [:])
    }

    private static func category(_ name: String, _ title: String, _ group: HealthGroup, since: Int,
                                 _ labels: [Int: String] = Labels.event) -> HealthTypeInfo {
        HealthTypeInfo(identifier: "HKCategoryTypeIdentifier" + name, title: title, group: group, kind: .category,
                       unit: nil, scale: 1, since: since, labels: labels)
    }

    private static func symptom(_ name: String, _ title: String, since: Int = 13,
                                _ labels: [Int: String] = Labels.severity) -> HealthTypeInfo {
        category(name, title, .symptoms, since: since, labels)
    }

    static let workouts = HealthTypeInfo(identifier: "HKWorkoutTypeIdentifier", title: "Entrenamientos",
                                         group: .workouts, kind: .workout, unit: nil, scale: 1, since: 8, labels: [:])

    /// Every type, in the order the explorer lists them within their group.
    static let all: [HealthTypeInfo] = [
        // Activity
        quantity("StepCount", "Pasos", .activity, .cumulative, "count"),
        quantity("DistanceWalkingRunning", "Distancia andando y corriendo", .activity, .cumulative, "m"),
        quantity("DistanceCycling", "Distancia en bici", .activity, .cumulative, "m"),
        quantity("DistanceWheelchair", "Distancia en silla de ruedas", .activity, .cumulative, "m", since: 10),
        quantity("DistanceSwimming", "Distancia nadando", .activity, .cumulative, "m", since: 10),
        quantity("SwimmingStrokeCount", "Brazadas", .activity, .cumulative, "count", since: 10),
        quantity("DistanceDownhillSnowSports", "Distancia en deportes de nieve", .activity, .cumulative, "m", since: 11),
        quantity("DistanceCrossCountrySkiing", "Distancia en esquí de fondo", .activity, .cumulative, "m", since: 18),
        quantity("DistancePaddleSports", "Distancia en piragüismo y pádel", .activity, .cumulative, "m", since: 18),
        quantity("DistanceRowing", "Distancia remando", .activity, .cumulative, "m", since: 18),
        quantity("DistanceSkatingSports", "Distancia patinando", .activity, .cumulative, "m", since: 18),
        quantity("PushCount", "Impulsos en silla de ruedas", .activity, .cumulative, "count", since: 10),
        quantity("FlightsClimbed", "Pisos subidos", .activity, .cumulative, "count"),
        quantity("ActiveEnergyBurned", "Energía activa", .activity, .cumulative, "kcal"),
        quantity("BasalEnergyBurned", "Energía en reposo", .activity, .cumulative, "kcal"),
        quantity("AppleExerciseTime", "Minutos de ejercicio", .activity, .cumulative, "min", since: 9),
        quantity("AppleMoveTime", "Minutos de movimiento", .activity, .cumulative, "min", since: 14),
        quantity("AppleStandTime", "Tiempo de pie", .activity, .cumulative, "min", since: 13),
        category("AppleStandHour", "Horas de pie", .activity, since: 9, Labels.stand),
        quantity("TimeInDaylight", "Tiempo a la luz del día", .activity, .cumulative, "min", since: 17),
        quantity("PhysicalEffort", "Esfuerzo físico", .activity, .discrete, "kcal/(kg*h)", since: 17),
        quantity("NikeFuel", "NikeFuel", .activity, .cumulative, "count"),
        // Workouts and their measures
        workouts,
        quantity("VO2Max", "VO2 máx.", .workouts, .discrete, "mL/(kg*min)", since: 11),
        quantity("EstimatedWorkoutEffortScore", "Esfuerzo estimado del entrenamiento", .workouts, .discrete, "effort",
                 since: 18),
        quantity("WorkoutEffortScore", "Esfuerzo del entrenamiento", .workouts, .discrete, "effort", since: 18),
        quantity("RunningSpeed", "Velocidad corriendo", .workouts, .discrete, "m/s", since: 16),
        quantity("RunningPower", "Potencia corriendo", .workouts, .discrete, "W", since: 16),
        quantity("RunningStrideLength", "Longitud de zancada", .workouts, .discrete, "m", since: 16),
        quantity("RunningVerticalOscillation", "Oscilación vertical", .workouts, .discrete, "cm", since: 16),
        quantity("RunningGroundContactTime", "Tiempo de contacto con el suelo", .workouts, .discrete, "ms", since: 16),
        quantity("CyclingSpeed", "Velocidad en bici", .workouts, .discrete, "m/s", since: 17),
        quantity("CyclingPower", "Potencia en bici", .workouts, .discrete, "W", since: 17),
        quantity("CyclingFunctionalThresholdPower", "Potencia umbral funcional", .workouts, .discrete, "W", since: 17),
        quantity("CyclingCadence", "Cadencia en bici", .workouts, .discrete, "count/min", since: 17),
        quantity("CrossCountrySkiingSpeed", "Velocidad en esquí de fondo", .workouts, .discrete, "m/s", since: 18),
        quantity("PaddleSportsSpeed", "Velocidad en piragüismo y pádel", .workouts, .discrete, "m/s", since: 18),
        quantity("RowingSpeed", "Velocidad remando", .workouts, .discrete, "m/s", since: 18),
        quantity("UnderwaterDepth", "Profundidad bajo el agua", .workouts, .discrete, "m", since: 16),
        quantity("WaterTemperature", "Temperatura del agua", .workouts, .discrete, "degC", since: 16),
        // Mobility
        quantity("WalkingSpeed", "Velocidad al caminar", .mobility, .discrete, "m/s", since: 14),
        quantity("WalkingStepLength", "Longitud del paso", .mobility, .discrete, "cm", since: 14),
        quantity("WalkingAsymmetryPercentage", "Asimetría al caminar", .mobility, .discrete, "%", since: 14),
        quantity("WalkingDoubleSupportPercentage", "Doble apoyo al caminar", .mobility, .discrete, "%", since: 14),
        quantity("StairAscentSpeed", "Velocidad subiendo escaleras", .mobility, .discrete, "m/s", since: 14),
        quantity("StairDescentSpeed", "Velocidad bajando escaleras", .mobility, .discrete, "m/s", since: 14),
        quantity("SixMinuteWalkTestDistance", "Distancia en la prueba de 6 minutos", .mobility, .discrete, "m",
                 since: 14),
        quantity("AppleWalkingSteadiness", "Estabilidad al caminar", .mobility, .discrete, "%", since: 15),
        category("AppleWalkingSteadinessEvent", "Aviso de estabilidad al caminar", .mobility, since: 15,
                 Labels.steadiness),
        quantity("NumberOfTimesFallen", "Caídas", .mobility, .cumulative, "count"),
        // Heart
        quantity("HeartRate", "Frecuencia cardíaca", .heart, .discrete, "count/min"),
        quantity("RestingHeartRate", "Frecuencia cardíaca en reposo", .heart, .discrete, "count/min", since: 11),
        quantity("WalkingHeartRateAverage", "Frecuencia cardíaca media al caminar", .heart, .discrete, "count/min",
                 since: 11),
        quantity("HeartRateVariabilitySDNN", "Variabilidad cardíaca (SDNN)", .heart, .discrete, "ms", since: 11),
        quantity("HeartRateRecoveryOneMinute", "Recuperación cardíaca en un minuto", .heart, .discrete, "count/min",
                 since: 16),
        quantity("AtrialFibrillationBurden", "Carga de fibrilación auricular", .heart, .discrete, "%", since: 16),
        category("HighHeartRateEvent", "Aviso de frecuencia cardíaca alta", .heart, since: 12),
        category("LowHeartRateEvent", "Aviso de frecuencia cardíaca baja", .heart, since: 12),
        category("IrregularHeartRhythmEvent", "Aviso de ritmo irregular", .heart, since: 12),
        category("LowCardioFitnessEvent", "Aviso de forma cardiorrespiratoria baja", .heart, since: 14, Labels.cardio),
        // Vitals
        quantity("OxygenSaturation", "Saturación de oxígeno", .vitals, .discrete, "%"),
        quantity("BodyTemperature", "Temperatura corporal", .vitals, .discrete, "degC"),
        quantity("BasalBodyTemperature", "Temperatura basal", .vitals, .discrete, "degC", since: 9),
        quantity("BloodPressureSystolic", "Tensión sistólica", .vitals, .discrete, "mmHg"),
        quantity("BloodPressureDiastolic", "Tensión diastólica", .vitals, .discrete, "mmHg"),
        quantity("BloodGlucose", "Glucosa en sangre", .vitals, .discrete, "mg/dL"),
        quantity("InsulinDelivery", "Insulina administrada", .vitals, .cumulative, "IU", since: 11),
        quantity("PeripheralPerfusionIndex", "Índice de perfusión periférica", .vitals, .discrete, "%"),
        quantity("ElectrodermalActivity", "Actividad electrodérmica", .vitals, .discrete, "uS"),
        quantity("BloodAlcoholContent", "Alcohol en sangre", .vitals, .discrete, "%"),
        // Respiratory
        quantity("RespiratoryRate", "Frecuencia respiratoria", .respiratory, .discrete, "count/min"),
        quantity("ForcedVitalCapacity", "Capacidad vital forzada", .respiratory, .discrete, "L"),
        quantity("ForcedExpiratoryVolume1", "Volumen espiratorio forzado en 1 s", .respiratory, .discrete, "L"),
        quantity("PeakExpiratoryFlowRate", "Flujo espiratorio máximo", .respiratory, .discrete, "L/min"),
        quantity("InhalerUsage", "Usos del inhalador", .respiratory, .cumulative, "count"),
        // Body measurements
        quantity("BodyMass", "Peso", .body, .discrete, "kg"),
        quantity("BodyMassIndex", "Índice de masa corporal", .body, .discrete, "count"),
        quantity("BodyFatPercentage", "Grasa corporal", .body, .discrete, "%"),
        quantity("LeanBodyMass", "Masa magra", .body, .discrete, "kg"),
        quantity("Height", "Altura", .body, .discrete, "cm"),
        quantity("WaistCircumference", "Perímetro de cintura", .body, .discrete, "cm", since: 11),
        // Sleep
        category("SleepAnalysis", "Sueño", .sleep, since: 8, Labels.sleep),
        quantity("AppleSleepingWristTemperature", "Temperatura de la muñeca durmiendo", .sleep, .discrete, "degC",
                 since: 16),
        quantity("AppleSleepingBreathingDisturbances", "Alteraciones respiratorias durmiendo", .sleep, .discrete,
                 "count", since: 18),
        category("SleepApneaEvent", "Aviso de posible apnea del sueño", .sleep, since: 18),
        // Nutrition
        quantity("DietaryEnergyConsumed", "Energía ingerida", .nutrition, .cumulative, "kcal"),
        quantity("DietaryCarbohydrates", "Hidratos de carbono", .nutrition, .cumulative, "g"),
        quantity("DietaryFiber", "Fibra", .nutrition, .cumulative, "g"),
        quantity("DietarySugar", "Azúcar", .nutrition, .cumulative, "g"),
        quantity("DietaryFatTotal", "Grasa total", .nutrition, .cumulative, "g"),
        quantity("DietaryFatSaturated", "Grasa saturada", .nutrition, .cumulative, "g"),
        quantity("DietaryFatMonounsaturated", "Grasa monoinsaturada", .nutrition, .cumulative, "g"),
        quantity("DietaryFatPolyunsaturated", "Grasa poliinsaturada", .nutrition, .cumulative, "g"),
        quantity("DietaryCholesterol", "Colesterol", .nutrition, .cumulative, "mg"),
        quantity("DietaryProtein", "Proteína", .nutrition, .cumulative, "g"),
        quantity("DietaryWater", "Agua", .nutrition, .cumulative, "mL", since: 9),
        quantity("DietaryCaffeine", "Cafeína", .nutrition, .cumulative, "mg", since: 9),
        quantity("NumberOfAlcoholicBeverages", "Bebidas alcohólicas", .nutrition, .cumulative, "count", since: 15),
        quantity("DietarySodium", "Sodio", .nutrition, .cumulative, "mg"),
        quantity("DietaryPotassium", "Potasio", .nutrition, .cumulative, "mg"),
        quantity("DietaryCalcium", "Calcio", .nutrition, .cumulative, "mg"),
        quantity("DietaryIron", "Hierro", .nutrition, .cumulative, "mg"),
        quantity("DietaryMagnesium", "Magnesio", .nutrition, .cumulative, "mg"),
        quantity("DietaryPhosphorus", "Fósforo", .nutrition, .cumulative, "mg"),
        quantity("DietaryZinc", "Zinc", .nutrition, .cumulative, "mg"),
        quantity("DietaryCopper", "Cobre", .nutrition, .cumulative, "mg"),
        quantity("DietaryManganese", "Manganeso", .nutrition, .cumulative, "mg"),
        quantity("DietarySelenium", "Selenio", .nutrition, .cumulative, "mcg"),
        quantity("DietaryChromium", "Cromo", .nutrition, .cumulative, "mcg"),
        quantity("DietaryMolybdenum", "Molibdeno", .nutrition, .cumulative, "mcg"),
        quantity("DietaryIodine", "Yodo", .nutrition, .cumulative, "mcg"),
        quantity("DietaryChloride", "Cloruro", .nutrition, .cumulative, "mg"),
        quantity("DietaryVitaminA", "Vitamina A", .nutrition, .cumulative, "mcg"),
        quantity("DietaryThiamin", "Tiamina (B1)", .nutrition, .cumulative, "mg"),
        quantity("DietaryRiboflavin", "Riboflavina (B2)", .nutrition, .cumulative, "mg"),
        quantity("DietaryNiacin", "Niacina (B3)", .nutrition, .cumulative, "mg"),
        quantity("DietaryPantothenicAcid", "Ácido pantoténico (B5)", .nutrition, .cumulative, "mg"),
        quantity("DietaryVitaminB6", "Vitamina B6", .nutrition, .cumulative, "mg"),
        quantity("DietaryBiotin", "Biotina (B8)", .nutrition, .cumulative, "mcg"),
        quantity("DietaryFolate", "Folato (B9)", .nutrition, .cumulative, "mcg"),
        quantity("DietaryVitaminB12", "Vitamina B12", .nutrition, .cumulative, "mcg"),
        quantity("DietaryVitaminC", "Vitamina C", .nutrition, .cumulative, "mg"),
        quantity("DietaryVitaminD", "Vitamina D", .nutrition, .cumulative, "mcg"),
        quantity("DietaryVitaminE", "Vitamina E", .nutrition, .cumulative, "mg"),
        quantity("DietaryVitaminK", "Vitamina K", .nutrition, .cumulative, "mcg"),
        // Hearing
        quantity("EnvironmentalAudioExposure", "Ruido ambiental", .hearing, .discrete, "dBASPL", since: 13),
        quantity("HeadphoneAudioExposure", "Volumen de los auriculares", .hearing, .discrete, "dBASPL", since: 13),
        quantity("EnvironmentalSoundReduction", "Reducción del ruido ambiental", .hearing, .discrete, "dBASPL",
                 since: 16),
        // HKCategoryTypeIdentifier.environmentalAudioExposureEvent keeps the identifier of the type it replaced.
        category("AudioExposureEvent", "Aviso de ruido ambiental", .hearing, since: 14, Labels.noise),
        category("HeadphoneAudioExposureEvent", "Aviso de volumen de los auriculares", .hearing, since: 14,
                 Labels.noise),
        // Cycle and reproductive health
        category("MenstrualFlow", "Menstruación", .cycle, since: 9, Labels.flow),
        category("IntermenstrualBleeding", "Sangrado intermenstrual", .cycle, since: 9),
        category("CervicalMucusQuality", "Flujo cervical", .cycle, since: 9, Labels.mucus),
        category("OvulationTestResult", "Test de ovulación", .cycle, since: 9, Labels.ovulation),
        category("PregnancyTestResult", "Test de embarazo", .cycle, since: 15, Labels.test),
        category("ProgesteroneTestResult", "Test de progesterona", .cycle, since: 15, Labels.test),
        category("SexualActivity", "Actividad sexual", .cycle, since: 9, Labels.sexual),
        category("Contraceptive", "Anticonceptivos", .cycle, since: 14, Labels.contraceptive),
        category("Pregnancy", "Embarazo", .cycle, since: 14),
        category("Lactation", "Lactancia", .cycle, since: 14),
        category("PersistentIntermenstrualBleeding", "Sangrado intermenstrual persistente", .cycle, since: 16),
        category("ProlongedMenstrualPeriods", "Periodos prolongados", .cycle, since: 16),
        category("IrregularMenstrualCycles", "Ciclos irregulares", .cycle, since: 16),
        category("InfrequentMenstrualCycles", "Ciclos poco frecuentes", .cycle, since: 16),
        category("BleedingDuringPregnancy", "Sangrado durante el embarazo", .cycle, since: 18),
        category("BleedingAfterPregnancy", "Sangrado después del embarazo", .cycle, since: 18),
        // Symptoms
        symptom("AbdominalCramps", "Calambres abdominales"),
        symptom("Acne", "Acné"),
        symptom("AppetiteChanges", "Cambios de apetito", Labels.appetite),
        symptom("BladderIncontinence", "Incontinencia urinaria", since: 14),
        symptom("Bloating", "Hinchazón"),
        symptom("BreastPain", "Dolor mamario"),
        symptom("ChestTightnessOrPain", "Opresión o dolor en el pecho"),
        symptom("Chills", "Escalofríos"),
        symptom("Constipation", "Estreñimiento"),
        symptom("Coughing", "Tos"),
        symptom("Diarrhea", "Diarrea"),
        symptom("Dizziness", "Mareo"),
        symptom("DrySkin", "Piel seca", since: 14),
        symptom("Fainting", "Desmayo"),
        symptom("Fatigue", "Fatiga"),
        symptom("Fever", "Fiebre"),
        symptom("GeneralizedBodyAche", "Dolor corporal generalizado"),
        symptom("HairLoss", "Caída del pelo", since: 14),
        symptom("Headache", "Dolor de cabeza"),
        symptom("Heartburn", "Ardor de estómago"),
        symptom("HotFlashes", "Sofocos"),
        symptom("LossOfSmell", "Pérdida del olfato"),
        symptom("LossOfTaste", "Pérdida del gusto"),
        symptom("LowerBackPain", "Dolor lumbar"),
        symptom("MemoryLapse", "Lapsus de memoria", since: 14),
        symptom("MoodChanges", "Cambios de humor", Labels.presence),
        symptom("Nausea", "Náuseas"),
        symptom("NightSweats", "Sudores nocturnos", since: 14),
        symptom("PelvicPain", "Dolor pélvico"),
        symptom("RapidPoundingOrFlutteringHeartbeat", "Palpitaciones"),
        symptom("RunnyNose", "Moqueo"),
        symptom("ShortnessOfBreath", "Falta de aire"),
        symptom("SinusCongestion", "Congestión nasal"),
        symptom("SkippedHeartbeat", "Latido saltado"),
        symptom("SleepChanges", "Cambios en el sueño", Labels.presence),
        symptom("SoreThroat", "Dolor de garganta"),
        symptom("VaginalDryness", "Sequedad vaginal", since: 14),
        symptom("Vomiting", "Vómitos"),
        symptom("Wheezing", "Sibilancias"),
        // Other
        category("MindfulSession", "Minutos de atención plena", .other, since: 10),
        category("ToothbrushingEvent", "Cepillado de dientes", .other, since: 13),
        category("HandwashingEvent", "Lavado de manos", .other, since: 14),
        quantity("UVExposure", "Índice UV", .other, .discrete, "count"),
    ]

    /// The types this iPhone has and can read in the catalog's units.
    static func supported() -> [HealthTypeInfo] { all.filter(\.supported) }
}
