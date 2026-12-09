import Combine
import CoreLocation
import Foundation

/// A single observation, deliberately independent of the OS permission state for unit tests.
struct LocationFix {
    let latitude: Double
    let longitude: Double
    let accuracy: Double
    let observedAt: Date

    init?(_ location: CLLocation, now: Date = Date()) {
        let coordinate = location.coordinate
        let age = now.timeIntervalSince(location.timestamp)
        guard CLLocationCoordinate2DIsValid(coordinate),
              location.horizontalAccuracy.isFinite,
              (0...100_000).contains(location.horizontalAccuracy),
              (-5...60).contains(age) else { return nil }
        // Match remote_devices.DECIMALS: do not transmit more precision than the server retains.
        latitude = (coordinate.latitude * 10_000).rounded() / 10_000
        longitude = (coordinate.longitude * 10_000).rounded() / 10_000
        accuracy = max(1, location.horizontalAccuracy.rounded(.up))
        observedAt = location.timestamp
    }

    func event() -> DeviceEvent {
        DeviceEvent(capability: "phone.place", type: "place", from: observedAt, to: observedAt,
                    payload: ["lat": .double(latitude), "lon": .double(longitude), "accuracy": .double(accuracy)])
    }
}

/// One explicit request, not a tracking service. A new manager per request prevents late callbacks from
/// a cancelled request being attributed to another request. All callbacks use its main run loop.
@MainActor
final class LocationWatcher: NSObject, ObservableObject, CLLocationManagerDelegate {
    @Published private(set) var busy = false
    @Published private(set) var status: String?
    private var manager: CLLocationManager?
    private var timeout: Task<Void, Never>?
    private var requestID: UUID?
    private var clientID: String?
    private var askedPermission = false
    private var askedFix = false

    func capture() {
        guard !busy else { return }
        guard let tokens = Auth.load(),
              Config.hasCapability("phone.place", in: tokens.scope) else {
            status = "Vuelve a entrar para autorizar la ubicación."
            return
        }
        let id = UUID()
        requestID = id
        clientID = tokens.clientID
        busy = true
        status = "Esperando ubicación…"
        askedPermission = false
        askedFix = false
        let newManager = CLLocationManager()
        manager = newManager
        newManager.desiredAccuracy = kCLLocationAccuracyHundredMeters
        newManager.delegate = self
        timeout = Task { [weak self] in
            do { try await Task.sleep(nanoseconds: 60_000_000_000) } catch { return }
            guard let self, self.requestID == id else { return }
            self.finish("No se obtuvo una ubicación reciente. Inténtalo otra vez.")
        }
        proceed(newManager)
    }

    func cancel() {
        guard manager != nil else { return } // an already submitted event belongs to the normal outbox
        finish("Captura cancelada.")
    }

    private func stopSensor() {
        timeout?.cancel()
        timeout = nil
        manager?.delegate = nil
        manager?.stopUpdatingLocation()
        manager = nil
    }

    private func finish(_ message: String) {
        stopSensor()
        requestID = nil
        clientID = nil
        busy = false
        status = message
    }

    private func proceed(_ source: CLLocationManager) {
        guard source === manager, busy else { return }
        switch source.authorizationStatus {
        case .notDetermined:
            if !askedPermission {
                askedPermission = true
                source.requestWhenInUseAuthorization()
            }
        case .authorizedAlways, .authorizedWhenInUse:
            if !askedFix {
                askedFix = true
                source.requestLocation()
            }
        case .restricted, .denied:
            finish("Ubicación no autorizada. Puedes cambiar el permiso en Ajustes.")
        @unknown default:
            finish("No se conoce el estado del permiso de ubicación.")
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        proceed(manager)
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard manager === self.manager, let id = requestID,
              let expectedClient = clientID else { return }
        guard manager.authorizationStatus == .authorizedAlways ||
              manager.authorizationStatus == .authorizedWhenInUse else {
            finish("Ubicación no autorizada.")
            return
        }
        let now = Date()
        guard let fix = locations.sorted(by: { $0.timestamp > $1.timestamp })
            .compactMap({ LocationFix($0, now: now) }).first else {
            finish("El iPhone no ha obtenido una posición reciente y válida.")
            return
        }
        stopSensor()
        status = "Enviando ubicación…"
        Task { [weak self] in
            guard let self, self.requestID == id,
                  let tokens = Auth.load(), tokens.clientID == expectedClient,
                  Config.hasCapability("phone.place", in: tokens.scope) else {
                if self?.requestID == id { self?.finish("La sesión de INFINITO ha cambiado.") }
                return
            }
            let outcome = await Sender.shared.send(fix.event())
            guard self.requestID == id else { return }
            self.finish(outcome.spoken)
        }
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        guard manager === self.manager else { return }
        finish("No se pudo obtener la ubicación. Comprueba el permiso e inténtalo otra vez.")
    }
}
