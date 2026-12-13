import BackgroundTasks
import Foundation

/// HEALTH-8, H8-4: a second way back for the sending of Apple Health, besides HealthKit waking the app. iOS runs an app
/// refresh when it sees fit (often a few times a day, never on a fixed clock, never after the app is closed by
/// swiping it away), and each one does a short pass: what HealthKit did not wake the app for still goes.
enum HealthRefresh {
    static let identifier = "com.infinitomemory.app.health-refresh"
    static let every: TimeInterval = 3_600

    /// Before the end of the launch, as iOS requires.
    static func register() {
        BGTaskScheduler.shared.register(forTaskWithIdentifier: identifier, using: .main) { task in
            MainActor.assumeIsolated {
                schedule()
                let done = HealthOnce()
                done.set { task.setTaskCompleted(success: true) }
                task.expirationHandler = { Task { @MainActor in done.fire() } }
                Task { @MainActor in
                    await HealthSync.shared.run(only: nil, until: Date().addingTimeInterval(HealthSync.backgroundTime))
                    done.fire()
                }
            }
        }
    }

    /// Asks for the next one, when the app leaves the screen and after each refresh, while the sending is on.
    @MainActor
    static func schedule() {
        guard HealthSync.shared.enabled else {
            BGTaskScheduler.shared.cancel(taskRequestWithIdentifier: identifier)
            return
        }
        let request = BGAppRefreshTaskRequest(identifier: identifier)
        request.earliestBeginDate = Date(timeIntervalSinceNow: every)
        try? BGTaskScheduler.shared.submit(request)
    }
}
