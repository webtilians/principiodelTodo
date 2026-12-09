import Combine
import CoreLocation
import Foundation
import UIKit

@MainActor
final class VisitWatcher: NSObject, ObservableObject, CLLocationManagerDelegate {
    @Published private(set) var enabled = false
    @Published private(set) var monitoring = false
    @Published private(set) var sending = false
    @Published private(set) var waiting = 0
    @Published private(set) var status: String?

    private let manager = CLLocationManager()
    private let file = VisitFile()
    private let optInKey = "visit_monitoring_opt_in"
    private var ledger: VisitLedger?
    private var loaded = false
    private var storageBlocked = false

    override init() {
        super.init()
        manager.delegate = self
        reconcile()
    }

    private func session() -> Tokens? {
        guard let tokens = Auth.load(), Config.hasCapability("phone.visit", in: tokens.scope) else { return nil }
        return tokens
    }

    private func matches(_ item: VisitLedger) -> Bool {
        guard session()?.clientID == item.clientID, let data = Keychain.read("device_id") else { return false }
        return String(data: data, encoding: .utf8) == item.deviceID
    }

    private func restore() {
        guard !loaded else { return }
        do {
            ledger = try file.load()
            loaded = true
            storageBlocked = false
            enabled = ledger != nil && UserDefaults.standard.bool(forKey: optInKey)
            waiting = ledger?.pending.count ?? 0
            if !enabled && ledger != nil { _ = disable() }
        } catch {
            storageBlocked = true
            stop()
            status = "No se pudo leer el archivo de visitas. No se sobrescribirá."
        }
    }

    private func persist(_ item: VisitLedger) -> Bool {
        do {
            try file.save(item)
            ledger = item
            waiting = item.pending.count
            enabled = true
            storageBlocked = false
            return true
        } catch {
            storageBlocked = true
            stop()
            status = "No se pudo guardar el archivo de visitas. Detección detenida; revisa el almacenamiento."
            return false
        }
    }

    private func stop() {
        manager.stopMonitoringVisits()
        monitoring = false
    }

    func reconcile() {
        restore()
        guard UserDefaults.standard.bool(forKey: optInKey), let item = ledger, !storageBlocked else {
            stop(); return
        }
        // AfterFirstUnlock Keychain and file protection allow capture when locked. Missing credentials
        // may mean the first unlock has not happened yet: pause without destroying the queue.
        guard let current = session(), let device = Keychain.read("device_id") else { stop(); return }
        guard current.clientID == item.clientID, String(data: device, encoding: .utf8) == item.deviceID else {
            _ = disable(); return
        }
        guard manager.authorizationStatus == .authorizedAlways else {
            stop()
            status = "Visitas en pausa: falta el permiso Siempre."
            return
        }
        if item.pending.count >= VisitLedger.limit {
            stop()
            status = "Cola llena. Abre la app y envía las visitas para continuar."
            return
        }
        if !monitoring {
            manager.startMonitoringVisits()
            monitoring = true
            status = "Detectando visitas aproximadas; iOS decide cuándo notifica cada estancia."
        }
    }

    func enable() {
        restore()
        guard loaded, !storageBlocked, ledger == nil, !sending, let tokens = session(),
              UIApplication.shared.applicationState == .active else { return }
        let item = VisitLedger(clientID: tokens.clientID, deviceID: Keychain.deviceID, enabledAt: Date())
        guard persist(item) else { return }
        UserDefaults.standard.set(true, forKey: optInKey)
        requestPermission()
    }

    func requestPermission() {
        guard enabled, UIApplication.shared.applicationState == .active else { return }
        switch manager.authorizationStatus {
        case .notDetermined:
            manager.requestWhenInUseAuthorization()
        case .authorizedWhenInUse:
            manager.requestAlwaysAuthorization()
        case .authorizedAlways:
            reconcile()
        case .denied, .restricted:
            status = "Permiso denegado. Puedes cambiarlo en Ajustes del iPhone."
        @unknown default:
            status = "Estado de permiso desconocido."
        }
    }

    @discardableResult
    func disable() -> Bool {
        // Persist the user's off switch even if deletion fails; never restart on next launch.
        UserDefaults.standard.set(false, forKey: optInKey)
        stop()
        do {
            try file.clear()
            ledger = nil
            enabled = false
            loaded = true
            storageBlocked = false
            waiting = 0
            status = "Visitas desactivadas; pendientes locales eliminadas."
            return true
        } catch {
            storageBlocked = true
            status = "No se pudieron eliminar las visitas. La detección está detenida."
            return false
        }
    }

    func scene(active: Bool) {
        reconcile()
        if active { Task { await flush() } }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        reconcile()
    }

    func locationManager(_ manager: CLLocationManager, didVisit visit: CLVisit) {
        guard UserDefaults.standard.bool(forKey: optInKey), monitoring, !storageBlocked,
              manager.authorizationStatus == .authorizedAlways,
              var item = ledger, matches(item) else { return }
        guard let event = VisitCapture.event(arrival: visit.arrivalDate, departure: visit.departureDate,
                                             coordinate: visit.coordinate, accuracy: visit.horizontalAccuracy,
                                             enabledAt: item.enabledAt, deviceID: item.deviceID, now: Date()) else { return }
        guard item.add(event), persist(item) else { return }
        reconcile()
        if UIApplication.shared.applicationState == .active { Task { await flush() } }
    }

    func flush() async {
        guard UserDefaults.standard.bool(forKey: optInKey), !sending, !storageBlocked,
              UIApplication.shared.applicationState == .active,
              manager.authorizationStatus == .authorizedAlways, var item = ledger, matches(item) else { return }
        if item.prune(now: Date()) > 0 {
            guard persist(item) else { return }
            status = "Se han eliminado visitas que superaron siete días sin envío."
        }
        sending = true
        defer { sending = false; reconcile() }
        // Leave the rest durable if the user backgrounds the app, the network fails or the server throttles us.
        for _ in 0..<10 {
            guard UserDefaults.standard.bool(forKey: optInKey),
                  UIApplication.shared.applicationState == .active, manager.authorizationStatus == .authorizedAlways,
                  let current = ledger, matches(current), current.enabledAt == item.enabledAt,
                  let event = current.pending.first else { return }
            let result = await Sender.shared.sendConfirmedObservation(event, clientID: current.clientID)
            guard UserDefaults.standard.bool(forKey: optInKey),
                  var next = ledger, next.enabledAt == current.enabledAt, matches(next) else { return }
            switch result {
            case .saved:
                next.pending.removeAll { $0.id == event.id }
                guard persist(next) else { return }
                Journal.add("Visita aproximada guardada.", ok: true)
                status = "Visita guardada en INFINITO."
            case .waiting:
                status = "Sin confirmación del servidor. Las visitas siguen en el iPhone."
                return
            case .signedOut:
                status = "La sesión ha cambiado. No se enviará a otra cuenta."
                return
            case .refused(let why):
                // Retain the queue; an old backend or disabled capability must not silently lose a visit.
                status = "El servidor no acepta la visita: " + why
                return
            }
            if next.pending.isEmpty { return }
            do { try await Task.sleep(nanoseconds: 3_100_000_000) } catch { return }
        }
    }
}
