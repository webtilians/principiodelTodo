import Combine
import CoreLocation
import Foundation

@MainActor
final class TripWatcher: NSObject, ObservableObject, CLLocationManagerDelegate {
    @Published private(set) var recording = false
    @Published private(set) var awaitingPermission = false
    @Published private(set) var pending = false
    @Published private(set) var sending = false
    @Published private(set) var storageBlocked = false
    @Published private(set) var sampleCount = 0
    @Published private(set) var status: String?

    private let file = TripFile()
    private var capture: TripCapture?
    private var loaded = false
    private var active = true
    private var manager: CLLocationManager?
    private var deadline: Task<Void, Never>?
    private var requestedPermission = false

    private var now: Int { Int(Date().timeIntervalSince1970) }

    private func authorizedSession() -> Tokens? {
        guard let tokens = Auth.load(), Config.hasCapability("phone.track", in: tokens.scope) else { return nil }
        return tokens
    }

    private func matches(_ item: TripCapture) -> Bool {
        guard authorizedSession()?.clientID == item.clientID,
              let data = Keychain.read("device_id") else { return false }
        return String(data: data, encoding: .utf8) == item.deviceID
    }

    private func update() {
        sampleCount = capture?.samples.count ?? 0
        pending = capture != nil && !recording && !awaitingPermission
    }

    private func persist(_ item: TripCapture) -> Bool {
        do {
            try file.save(item)
            capture = item
            update()
            return true
        } catch {
            stopSensor()
            storageBlocked = true
            update()
            status = "No se pudo escribir el trayecto. Se conserva la última copia local; descarta o reintenta al abrir."
            return false
        }
    }

    private func restore() {
        guard !loaded else { return }
        do {
            capture = try file.load()
            loaded = true
            storageBlocked = false
            guard var item = capture else { update(); return }
            if !matches(item) || now - item.started >= TripCapture.maxAge {
                discard()
                return
            }
            if item.ended == nil {
                item.recoverInterrupted()
                guard persist(item) else { return }
                status = "Trayecto interrumpido recuperado hasta la última posición. No se ha reiniciado el GPS."
            }
            update()
        } catch {
            storageBlocked = true
            status = "No se pudo leer el trayecto local. No se sobrescribirá."
        }
    }

    func scene(active value: Bool) {
        active = value
        if value {
            restore()
            reconcileSession()
            if awaitingPermission, let manager { proceed(manager) }
            if recording, let capture, now >= capture.started + TripCapture.maxDuration { finish() }
        }
    }

    func reconcileSession() {
        // The initial SwiftUI refresh also restores a pending trip, even if scenePhase
        // has not changed since launch. Never restore while the app is in the background.
        if active && !loaded { restore() }
        if let capture, !sending,
           !matches(capture) || now - capture.started >= TripCapture.maxAge { discard() }
        if authorizedSession() == nil { cancelStart() }
    }

    func start() {
        restore()
        guard active, loaded, !storageBlocked, capture == nil, !sending, manager == nil,
              authorizedSession() != nil else { return }
        awaitingPermission = true
        requestedPermission = false
        status = "Esperando permiso de ubicación…"
        let source = CLLocationManager()
        manager = source
        source.delegate = self
        proceed(source)
    }

    private func proceed(_ source: CLLocationManager) {
        guard source === manager, awaitingPermission else { return }
        switch source.authorizationStatus {
        case .notDetermined:
            if active && !requestedPermission {
                requestedPermission = true
                source.requestWhenInUseAuthorization()
            }
        case .authorizedAlways, .authorizedWhenInUse:
            guard active else { return }
            guard let session = authorizedSession() else { cancelStart(); return }
            let item = TripCapture(clientID: session.clientID, deviceID: Keychain.deviceID, started: now)
            awaitingPermission = false
            recording = true
            guard persist(item) else { return }
            source.desiredAccuracy = kCLLocationAccuracyNearestTenMeters
            source.distanceFilter = 20
            source.activityType = .other
            source.pausesLocationUpdatesAutomatically = false
            source.allowsBackgroundLocationUpdates = true
            source.showsBackgroundLocationIndicator = true
            source.startUpdatingLocation()
            status = "Registrando posiciones. Puedes bloquear el iPhone."
            deadline = Task { [weak self] in
                do { try await Task.sleep(nanoseconds: UInt64(TripCapture.maxDuration) * 1_000_000_000) }
                catch { return }
                self?.finish()
            }
        case .denied, .restricted:
            cancelStart()
            status = "Ubicación no autorizada. Revisa Ajustes."
        @unknown default:
            cancelStart()
        }
    }

    func cancelStart() {
        guard awaitingPermission else { return }
        stopSensor()
        status = "Inicio cancelado."
    }

    private func stopSensor() {
        deadline?.cancel()
        deadline = nil
        manager?.delegate = nil
        manager?.stopUpdatingLocation()
        manager?.allowsBackgroundLocationUpdates = false
        manager = nil
        recording = false
        awaitingPermission = false
    }

    func finish() {
        guard recording, var item = capture else { return }
        stopSensor()
        item.finish(at: now)
        guard persist(item) else { return }
        status = item.samples.count >= 2
            ? "Trayecto finalizado. Pulsa Guardar para enviarlo."
            : "No hay dos posiciones válidas. Puedes descartarlo."
    }

    func discard() {
        guard !sending else { return }
        _ = discardForSignOut()
    }

    func discardForSignOut() -> Bool {
        guard !sending else { return false }
        stopSensor()
        do {
            try file.clear()
            capture = nil
            loaded = true
            storageBlocked = false
            update()
            status = "Trayecto local eliminado."
            return true
        } catch {
            storageBlocked = true
            update()
            status = "No se pudo eliminar el trayecto local."
            return false
        }
    }

    func send() async {
        guard active, !recording, !awaitingPermission, !sending, var item = capture,
              matches(item) else { return }
        if item.ended == nil {
            item.recoverInterrupted()
            guard persist(item) else { return }
        }
        guard let event = item.event(now: now) else {
            status = "Trayecto caducado o sin suficientes posiciones. Descártalo."
            return
        }
        sending = true
        status = "Enviando trayecto…"
        let outcome = await Sender.shared.sendCompletedTrip(event, clientID: item.clientID)
        sending = false
        switch outcome {
        case .saved:
            if discardForSignOut() {
                status = "Trayecto guardado en tu memoria."
                Journal.add("Trayecto GPS guardado.", ok: true)
            } else {
                status = "El servidor lo guardó, pero queda una copia local. Reenviar no duplica el recuerdo."
            }
        case .waiting:
            status = "Sin confirmación del servidor. El trayecto sigue en el iPhone; puedes reintentar."
        case .signedOut:
            status = "La sesión ha cambiado. No se enviará a otra cuenta."
        case .refused(let why):
            status = "El servidor rechazó el trayecto: " + why + ". Puedes reintentar o descartarlo."
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        guard manager === self.manager else { return }
        if awaitingPermission { proceed(manager) }
        else if recording && manager.authorizationStatus != .authorizedWhenInUse &&
                manager.authorizationStatus != .authorizedAlways {
            finish()
            status = "Permiso retirado; se detuvo el GPS. Revisa o descarta lo registrado."
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard manager === self.manager, recording, var item = capture else { return }
        guard matches(item) else { discard(); return }
        var changed = false
        for location in locations.sorted(by: { $0.timestamp < $1.timestamp }) {
            if let sample = TripSample(location), item.add(sample, now: now) { changed = true }
        }
        if changed && !persist(item) { return }
        if now >= item.started + TripCapture.maxDuration { finish() }
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        guard manager === self.manager else { return }
        if let error = error as? CLError, error.code == .locationUnknown { return }
        if recording { finish() } else { cancelStart() }
        status = "iOS interrumpió la ubicación. No se ha inventado ningún punto."
    }
}
