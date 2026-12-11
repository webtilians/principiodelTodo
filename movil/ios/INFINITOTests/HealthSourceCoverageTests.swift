import XCTest
@testable import INFINITO

final class HealthSourceCoverageTests: XCTestCase {
    func testCandidateIsOnlyANameOrBundleHeuristic() {
        XCTAssertTrue(HealthSourceInfo(name: "Salud", bundle: "com.huawei.example").isHuaweiCandidate)
        XCTAssertTrue(HealthSourceInfo(name: "HUAWEI Health", bundle: "example.health").isHuaweiCandidate)
        XCTAssertTrue(HealthSourceInfo(name: "华为运动健康", bundle: "example.health").isHuaweiCandidate)
        XCTAssertFalse(HealthSourceInfo(name: "Phone", bundle: "example.com.huawei.fake").isHuaweiCandidate)
        XCTAssertFalse(HealthSourceInfo(name: "Apple Watch", bundle: "com.apple.health").isHuaweiCandidate)
    }

    func testBoundPrioritizesHuaweiAndDeduplicates() {
        let ordinary = (0..<10).map { HealthSourceInfo(name: "Source \($0)", bundle: "example.\($0)") }
        let huawei = HealthSourceInfo(name: "Salud", bundle: "com.huawei.example")
        let result = HealthCoverageRow.prioritizedSources(ordinary + [huawei, huawei])
        XCTAssertEqual(result.count, 8)
        XCTAssertEqual(result.first, huawei)
        XCTAssertEqual(Set(result).count, 8)
        XCTAssertTrue(HealthCoverageRow.prioritizedSources(ordinary, limit: 0).isEmpty)
    }
}
