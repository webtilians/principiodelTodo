import Foundation
import simd

/// The devices page's count of shakes (remote_devices.SCRIPT), the same rules in Swift. Within a burst of strong
/// movement, each change of direction along the burst's own axis is a turn, and two turns are one shake (an isolated
/// flick has one or two, so it counts as one). A burst ends after a short quiet; an episode ends when the phone has
/// been still for `rest` seconds, and only then is it one event. Accelerations are in m/s², without gravity.
struct ShakeCounter {
    static let move = 1.5, still = 0.6, high = 11.0, low = 4.0
    static let rest: TimeInterval = 1.5, burstGap: TimeInterval = 0.3, peakGap: TimeInterval = 0.08
    static let maxShakes = 50, maxSeconds = 300.0

    struct Burst {
        var axis: SIMD3<Double>
        var sign = 1
        var armed = false
        var turns = 0
        var peaks = 1
        var lastPeak: TimeInterval
        var quietSince: TimeInterval?
    }

    struct Episode {
        var start: TimeInterval
        var quietSince: TimeInterval?
        var shakes = 0
        var burst: Burst?
    }

    /// One episode, done: how many shakes, and when it began and came to rest.
    struct Finished: Equatable {
        let shakes: Int
        let start: TimeInterval
        let end: TimeInterval
        var seconds: Double { end - start }
    }

    private(set) var episode: Episode?

    static func shakes(in burst: Burst?) -> Int {
        guard let burst, burst.peaks > 0 else { return 0 }
        return max(1, (burst.turns + 1) / 2)
    }

    /// The live count, as the screen shows it while the phone moves.
    var current: Int {
        guard let episode else { return 0 }
        return episode.shakes + ShakeCounter.shakes(in: episode.burst)
    }

    /// One reading; the episode it ends, if it ends one that is worth keeping.
    mutating func feed(_ v: SIMD3<Double>, at now: TimeInterval) -> Finished? {
        let size = simd_length(v)
        if episode == nil {
            if size < ShakeCounter.move { return nil }
            episode = Episode(start: now)
        }
        guard var current = episode else { return nil }
        if size > ShakeCounter.high {
            if var burst = current.burst {
                let along = simd_dot(v, burst.axis)
                if burst.armed && abs(along) > ShakeCounter.high && now - burst.lastPeak > ShakeCounter.peakGap {
                    let sign = along > 0 ? 1 : -1
                    if sign != burst.sign { burst.turns += 1 }
                    burst.sign = sign
                    burst.peaks += 1
                    burst.armed = false
                    burst.lastPeak = now
                }
                current.burst = burst
            } else {
                current.burst = Burst(axis: v / size, lastPeak: now)
            }
        }
        if var burst = current.burst {
            if abs(simd_dot(v, burst.axis)) < ShakeCounter.low { burst.armed = true }
            if size < ShakeCounter.low {
                if let quiet = burst.quietSince {
                    if now - quiet > ShakeCounter.burstGap {
                        current.shakes += ShakeCounter.shakes(in: burst)
                        current.burst = nil
                    } else {
                        current.burst = burst
                    }
                } else {
                    burst.quietSince = now
                    current.burst = burst
                }
            } else {
                burst.quietSince = nil
                current.burst = burst
            }
        }
        if size < ShakeCounter.still {
            if let quiet = current.quietSince {
                if now - quiet >= ShakeCounter.rest {
                    episode = nil
                    return ShakeCounter.finish(current, at: quiet)
                }
            } else {
                current.quietSince = now
            }
        } else {
            current.quietSince = nil
        }
        episode = current
        return nil
    }

    private static func finish(_ done: Episode, at end: TimeInterval) -> Finished? {
        let shakes = done.shakes + ShakeCounter.shakes(in: done.burst)
        let seconds = min(maxSeconds, max(0, end - done.start))
        if shakes == 0 && seconds < 1 { return nil }  // a nudge is not an experience
        return Finished(shakes: min(maxShakes, shakes), start: done.start, end: done.start + seconds)
    }

    /// How the phone lies, from gravity (in g, as CoreMotion gives it): the page's positions, from its angles.
    static func position(gravity g: SIMD3<Double>) -> String {
        if g.z < -0.9 { return "face_up" }
        if g.z > 0.9 { return "face_down" }
        if abs(g.y) >= 0.82 { return "upright" }
        if abs(g.x) > 0.82 { return "on_side" }
        return "tilted"
    }
}
