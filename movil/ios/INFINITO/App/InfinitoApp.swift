import SwiftUI
import UIKit

/// HealthKit may open the app in the background to tell it Apple Health changed: the watch has to be in place by the
/// end of the launch, before any screen (HealthSync), and so has the app refresh (HealthRefresh). A pass the lock
/// stopped goes on when the iPhone is unlocked.
final class AppDelegate: NSObject, UIApplicationDelegate {
    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        HealthRefresh.register()
        MainActor.assumeIsolated {
            HealthSync.shared.start()
            if OnDemandPhotos.enabled() { application.registerForRemoteNotifications() }
        }
        NotificationCenter.default.addObserver(forName: UIApplication.protectedDataDidBecomeAvailableNotification,
                                               object: nil, queue: .main) { _ in
            Task { @MainActor in await HealthSync.shared.unlocked() }
        }
        return true
    }

    func application(_ application: UIApplication, didRegisterForRemoteNotificationsWithDeviceToken deviceToken: Data) {
        Task { await OnDemandPhotos.shared.register(deviceToken) }
    }

    func application(_ application: UIApplication, didReceiveRemoteNotification userInfo: [AnyHashable: Any],
                     fetchCompletionHandler completionHandler: @escaping (UIBackgroundFetchResult) -> Void) {
        guard userInfo["infinito_photo_requests"] as? Int == 1, OnDemandPhotos.enabled() else {
            completionHandler(.noData)
            return
        }
        Task {
            let received = await OnDemandPhotos.shared.run()
            completionHandler(received ? .newData : .noData)
        }
    }
}

@main
struct InfinitoApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @StateObject private var model = AppModel()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
                .tint(Color.accentColor)
                .task(id: phase) {
                    guard phase == .active else { return }
                    if OnDemandPhotos.enabled() { UIApplication.shared.registerForRemoteNotifications() }
                    await OnDemandPhotos.shared.registerPush()
                    while !Task.isCancelled {
                        if OnDemandPhotos.enabled() { _ = await OnDemandPhotos.shared.run() }
                        try? await Task.sleep(nanoseconds: 5_000_000_000)
                    }
                }
        }
        .onChange(of: phase) { _, now in
            if now == .background { model.location.cancel() }
            model.scene(active: now == .active)
        }
    }
}

/// What the screen shows, and the person's few actions.
@MainActor
final class AppModel: ObservableObject {
    @Published private(set) var signedIn = Auth.load() != nil
    @Published private(set) var busy = false
    @Published var problem: String?
    @Published private(set) var journal = Journal.lines()
    @Published private(set) var waiting = 0
    /// The person's switch for the motion sense: off until they turn it on (invariant 7).
    @Published var motionOn = UserDefaults.standard.bool(forKey: "motion_on") {
        didSet {
            UserDefaults.standard.set(motionOn, forKey: "motion_on")
            applyMotion()
        }
    }

    @Published private(set) var placeAuthorized = Auth.load().map {
        Config.hasCapability("phone.place", in: $0.scope)
    } ?? false
    @Published private(set) var trackAuthorized = Auth.load().map {
        Config.hasCapability("phone.track", in: $0.scope)
    } ?? false
    @Published private(set) var visitAuthorized = Auth.load().map {
        Config.hasCapability("phone.visit", in: $0.scope)
    } ?? false
    @Published private(set) var healthAuthorized = Auth.load().map {
        Config.hasCapability("phone.health", in: $0.scope)
    } ?? false
    let health = HealthSync.shared
    let visits = VisitWatcher()
    let trip = TripWatcher()
    let location = LocationWatcher()
    let motion = MotionWatcher()
    private var active = true

    init() {
        NotificationCenter.default.addObserver(forName: Journal.changed, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in await self?.refresh() }
        }
    }

    func scene(active now: Bool) {
        active = now
        applyMotion()
        trip.scene(active: now)
        visits.scene(active: now)
        if now {
            Task { await sendWaiting() }
            Task { await health.run(only: nil) }
        } else {
            HealthRefresh.schedule()
        }
    }

    private func applyMotion() {
        if signedIn && motionOn && active { motion.start() } else { motion.stop() }
    }

    func refresh() async {
        let tokens = Auth.load()
        signedIn = tokens != nil
        placeAuthorized = tokens.map { Config.hasCapability("phone.place", in: $0.scope) } ?? false
        if !signedIn || !placeAuthorized { location.cancel() }
        trackAuthorized = tokens.map { Config.hasCapability("phone.track", in: $0.scope) } ?? false
        trip.reconcileSession()
        visitAuthorized = tokens.map { Config.hasCapability("phone.visit", in: $0.scope) } ?? false
        visits.reconcile()
        healthAuthorized = tokens.map { Config.hasCapability("phone.health", in: $0.scope) } ?? false
        health.start()
        journal = Journal.lines()
        waiting = await Outbox.shared.count()
        applyMotion()
    }

    func sendWaiting() async {
        await Sender.shared.flush()
        await visits.flush()
        await refresh()
    }

    func signIn() async {
        busy = true
        problem = nil
        do {
            try await Auth.signIn()
        } catch AuthError.cancelled {
        } catch {
            problem = error.localizedDescription
        }
        busy = false
        await refresh()
        // Signing in again goes on with Apple Health by itself, where the earlier sign-in was (HealthSync.adopt).
        if signedIn { Task { await health.run(only: nil) } }
    }

    func signOut() async {
        guard !trip.sending, !visits.sending else { return }
        guard visits.disable() else {
            problem = "No se pudieron eliminar las visitas locales. Vuelve a intentarlo."
            return
        }
        guard trip.discardForSignOut() else {
            problem = "No se pudo borrar el trayecto local. Vuelve a intentarlo."
            return
        }
        motionOn = false
        location.cancel()
        health.signedOut()
        await OnDemandPhotos.shared.disable()
        let photoClient = Auth.load()?.clientID
        await Auth.signOut()
        if let photoClient {
            do { try await PhotoSync.shared.signOut(client: photoClient) }
            catch { problem = "Has salido. No se pudo borrar el índice de envíos de Fotos." }
        }
        await refresh()
    }
}
