import Foundation

/// Provenance is the app/source reported by HealthKit, not proof of the hardware
/// that measured a value. Never infer an installed or connected watch.
extension HealthSourceInfo {
    var isHuaweiCandidate: Bool {
        let identifier = bundle.lowercased()
        let title = name.lowercased()
        return identifier.hasPrefix("com.huawei.") ||
               title.contains("huawei") || title.contains("华为")
    }
}

struct HealthSourceCoverage: Identifiable, Equatable {
    let source: HealthSourceInfo
    /// Latest completed sample end date in the same window as the source inventory.
    /// This is measurement time, not synchronization time.
    let latestEnd: Date?
    let failed: Bool

    var id: HealthSourceInfo { source }
}

enum HealthCoverageState: Equatable {
    case notSelected
    case sourceError
    case noVisibleSources
    case otherSourcesOnly
    case huaweiCandidate
}

struct HealthCoverageRow: Identifiable, Equatable {
    let metric: HealthMetric
    let state: HealthCoverageState
    let sources: [HealthSourceInfo]
    let details: [HealthSourceCoverage]
    let detailsLimited: Bool
    var id: String { metric.rawValue }

    var candidates: [HealthSourceInfo] { sources.filter(\.isHuaweiCandidate) }

    var latestHuaweiEnd: Date? {
        details.filter { $0.source.isHuaweiCandidate && !$0.failed }.compactMap(\.latestEnd).max()
    }

    /// The seven categories are shown even when only some were requested.
    /// An absent source is not proof of a revoked permission or no activity.
    static func rows(from results: [HealthMetricResult]) -> [HealthCoverageRow] {
        HealthMetric.allCases.map { metric in
            guard let result = results.first(where: { $0.metric == metric }) else {
                return HealthCoverageRow(metric: metric, state: .notSelected,
                                         sources: [], details: [], detailsLimited: false)
            }
            let state: HealthCoverageState
            if result.sourceFailed { state = .sourceError }
            else if result.sources.isEmpty { state = .noVisibleSources }
            else if result.sources.contains(where: \.isHuaweiCandidate) { state = .huaweiCandidate }
            else { state = .otherSourcesOnly }
            return HealthCoverageRow(metric: metric, state: state, sources: result.sources,
                                     details: result.coverage, detailsLimited: result.coverageLimited)
        }
    }

    /// Bound extra queries per category. Prioritize candidate sources, retaining
    /// the complete source inventory separately so a cap never means "no Huawei".
    static func prioritizedSources(_ sources: [HealthSourceInfo], limit: Int = 8) -> [HealthSourceInfo] {
        Array(Set(sources).sorted {
            if $0.isHuaweiCandidate != $1.isHuaweiCandidate { return $0.isHuaweiCandidate }
            if $0.bundle != $1.bundle { return $0.bundle < $1.bundle }
            return $0.name < $1.name
        }.prefix(max(0, limit)))
    }
}
