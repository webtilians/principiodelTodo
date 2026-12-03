import CoreMotion
import Foundation
import simd

/// The motion sense: while the person has it on and the app is in front, CoreMotion's readings go through the
/// ShakeCounter, and each episode, once the phone is still again, is one phone.motion event. No reading leaves the
/// phone; iOS stops the readings when the app goes to the background.
@MainActor
final class MotionWatcher: ObservableObject {
    static let standardGravity = 9.80665

    @Published private(set) var running = false
    @Published private(set) var shakes = 0
    @Published private(set) var lastPosition = "unknown"

    private let manager = CMMotionManager()
    private let queue = OperationQueue()
    private var counter = ShakeCounter()
    private var gravity = SIMD3<Double>(0, 0, -1)

    var available: Bool { manager.isDeviceMotionAvailable }

    func start() {
        guard !running, manager.isDeviceMotionAvailable else { return }
        running = true
        counter = ShakeCounter()
        manager.deviceMotionUpdateInterval = 1.0 / 50.0
        queue.maxConcurrentOperationCount = 1
        manager.startDeviceMotionUpdates(to: queue) { [weak self] motion, _ in
            guard let motion else { return }
            let a = motion.userAcceleration, g = motion.gravity
            let linear = SIMD3<Double>(a.x, a.y, a.z) * MotionWatcher.standardGravity
            let down = SIMD3<Double>(g.x, g.y, g.z)
            let now = Date().timeIntervalSince1970
            Task { @MainActor in self?.feed(linear, gravity: down, at: now) }
        }
    }

    func stop() {
        guard running else { return }
        manager.stopDeviceMotionUpdates()
        running = false
        counter = ShakeCounter()
        shakes = 0
    }

    private func feed(_ linear: SIMD3<Double>, gravity down: SIMD3<Double>, at now: TimeInterval) {
        guard running else { return }
        gravity = down
        let done = counter.feed(linear, at: now)
        shakes = counter.current
        lastPosition = ShakeCounter.position(gravity: gravity)
        guard let done else { return }
        let event = DeviceEvent.motion(shakes: done.shakes, position: lastPosition,
                                       from: Date(timeIntervalSince1970: done.start),
                                       to: Date(timeIntervalSince1970: done.end))
        Task { _ = await Sender.shared.send(event) }
    }
}
