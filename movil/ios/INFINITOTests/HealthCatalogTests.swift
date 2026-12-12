import XCTest
import HealthKit
@testable import INFINITO

final class HealthCatalogTests: XCTestCase {
    private func matches(_ pattern: String, _ text: String) -> Bool {
        text.range(of: pattern, options: .regularExpression) != nil
    }

    private func info(_ identifier: String) throws -> HealthTypeInfo {
        try XCTUnwrap(HealthCatalog.all.first { $0.identifier == identifier }, identifier)
    }

    private func row(_ value: Double, minutes: Double = 0, extras: [String: Double] = [:]) -> HealthSampleRow {
        let start = Date(timeIntervalSince1970: 1_765_353_600)
        return HealthSampleRow(id: UUID(), start: start, end: start.addingTimeInterval(minutes * 60), value: value,
                               extras: extras, source: HealthSourceInfo(name: "Example", bundle: "example.health"),
                               device: nil, userEntered: false)
    }

    /// The names and units the server takes (remote_device_health.TYPE and UNIT), each type once.
    func testEveryEntryIsWellFormedAndListedOnce() throws {
        let ids = HealthCatalog.all.map(\.identifier)
        XCTAssertEqual(Set(ids).count, ids.count)
        XCTAssertGreaterThan(ids.count, 150)
        for info in HealthCatalog.all {
            XCTAssertTrue(matches("^HK(Quantity|Category|Workout)TypeIdentifier[A-Za-z0-9]{0,80}$", info.identifier),
                          info.identifier)
            XCTAssertFalse(info.title.isEmpty, info.identifier)
            switch info.kind {
            case .cumulative, .discrete:
                XCTAssertTrue(info.identifier.hasPrefix("HKQuantityTypeIdentifier"), info.identifier)
                let unit = try XCTUnwrap(info.unit, info.identifier)
                XCTAssertTrue(matches("^[A-Za-z0-9%/*^().°_ -]{1,24}$", unit), unit)
                XCTAssertEqual(info.scale, unit == "%" ? 100 : 1, info.identifier)
            case .category:
                XCTAssertTrue(info.identifier.hasPrefix("HKCategoryTypeIdentifier"), info.identifier)
                XCTAssertNil(info.unit, info.identifier)
            case .workout:
                XCTAssertEqual(info.identifier, HKObjectType.workoutType().identifier)
            }
        }
    }

    /// Every type this iOS has resolves, reads in its unit and adds up as the catalog says: a wrong unit would
    /// leave a type out and a wrong kind would make the server add up what it should average.
    func testEveryTypeExistsOnThisIOSReadsInItsUnitAndAddsUpAsSaid() {
        let major = ProcessInfo.processInfo.operatingSystemVersion.majorVersion
        let present = HealthCatalog.all.filter { $0.since <= major }
        for info in present {
            let type = info.sampleType
            XCTAssertEqual(type?.identifier, info.identifier, info.identifier)
            if info.kind == .cumulative || info.kind == .discrete {
                let quantity = type as? HKQuantityType
                let unit = info.healthKitUnit
                XCTAssertNotNil(unit, info.identifier)
                if let quantity, let unit {
                    XCTAssertTrue(quantity.is(compatibleWith: unit), "\(info.identifier) in \(unit.unitString)")
                    XCTAssertEqual(quantity.aggregationStyle == .cumulative, info.kind == .cumulative, info.identifier)
                }
            }
            XCTAssertTrue(info.supported, info.identifier)
        }
        XCTAssertEqual(HealthCatalog.supported().map(\.identifier), present.map(\.identifier))
        // A Swift name is not always its identifier: this one kept the old type's.
        XCTAssertNotNil(try? info(HKCategoryTypeIdentifier.environmentalAudioExposureEvent.rawValue))
    }

    func testValuesAreReadInTheCatalogUnitAndSaidInWords() throws {
        let spanish = Locale(identifier: "es_ES")
        let now = Date(timeIntervalSince1970: 1_765_353_600)
        let oxygen = try info(HKQuantityTypeIdentifier.oxygenSaturation.rawValue)
        let sample = HKQuantitySample(type: HKQuantityType(.oxygenSaturation),
                                      quantity: HKQuantity(unit: .percent(), doubleValue: 0.97), start: now, end: now)
        let measured = try XCTUnwrap(oxygen.measure(sample))
        XCTAssertEqual(measured.value, 97, accuracy: 0.000_1)
        XCTAssertEqual(oxygen.describe(row(measured.value), locale: spanish), "97 %")
        // A value in a unit the type cannot be read in is left out, never read: HealthKit would stop the app.
        let pulse = try info(HKQuantityTypeIdentifier.heartRate.rawValue)
        XCTAssertNil(pulse.measure(sample))
        XCTAssertEqual(pulse.describe(row(61), locale: spanish), "61 lpm")
        XCTAssertEqual(try info(HKQuantityTypeIdentifier.respiratoryRate.rawValue).shownUnit, "/min")
        XCTAssertEqual(try info(HKQuantityTypeIdentifier.stepCount.rawValue).describe(row(12_345.5), locale: spanish),
                       "12.345,5")
        XCTAssertEqual(try info(HKQuantityTypeIdentifier.bodyTemperature.rawValue).describe(row(36.6), locale: spanish),
                       "36,6 °C")

        let sleep = try info(HKCategoryTypeIdentifier.sleepAnalysis.rawValue)
        let night = HKCategorySample(type: HKCategoryType(.sleepAnalysis), value: 4, start: now,
                                     end: now.addingTimeInterval(3_600))
        XCTAssertEqual(try XCTUnwrap(sleep.measure(night)).value, 4)
        XCTAssertEqual(sleep.describe(row(4)), "Sueño profundo")
        XCTAssertEqual(sleep.describe(row(9)), "Valor 9")
        XCTAssertEqual(try info(HKCategoryTypeIdentifier.headache.rawValue).describe(row(3)), "Moderado")
        XCTAssertEqual(try info(HKCategoryTypeIdentifier.highHeartRateEvent.rawValue).describe(row(0)), "Registrado")

        let workout = HealthCatalog.workouts.describe(row(Double(HKWorkoutActivityType.running.rawValue), minutes: 45,
                                                          extras: ["kcal": 410, "m": 7_200]), locale: spanish)
        XCTAssertEqual(workout, "Carrera · 45 min · 410 kcal · 7,2 km")
    }

    func testOnlyAYesSaysASampleWasTypedInByHand() {
        XCTAssertTrue(HealthSampleRow.userEntered([HKMetadataKeyWasUserEntered: true]))
        XCTAssertTrue(HealthSampleRow.userEntered([HKMetadataKeyWasUserEntered: NSNumber(value: true)]))
        XCTAssertFalse(HealthSampleRow.userEntered([HKMetadataKeyWasUserEntered: false]))
        XCTAssertFalse(HealthSampleRow.userEntered(["Other": true]))
        XCTAssertFalse(HealthSampleRow.userEntered(nil))
    }
}
