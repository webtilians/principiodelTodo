import Foundation

/// Sends events to the Device API. What the network or the server's pace holds back goes to the Outbox and is sent
/// again, in order, the next time anything is sent or the app comes to the front.
actor Sender {
    static let shared = Sender()

    enum Outcome: Equatable {
        case saved(String?)     // the server's words for the memory, when it wrote one now
        case waiting            // kept in the Outbox, to be sent again
        case refused(String)    // the server will never take it: why
        case signedOut

        /// What Siri or a shortcut says back.
        var spoken: String {
            switch self {
            case .saved: return "Guardado en tu memoria."
            case .waiting: return "Sin conexión: lo mando en cuanto pueda."
            case .refused(let why): return "INFINITO no lo ha guardado: \(why)"
            case .signedOut: return "Entra antes en INFINITO desde la app."
            }
        }
    }

    private enum Posted {
        case ok([String: Any])
        case later
        case refused(String)
        /// 403: this sign-in may not send that capability now (not granted, switched off, another device).
        case off(String)
        case signedOut
    }

    private var flushing = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private var lastOutcomes: [String: Outcome] = [:]

    /// One event: sent now if it can be, or kept for later. What was waiting goes first.
    func send(_ event: DeviceEvent) async -> Outcome {
        await Outbox.shared.add(event)
        await flush()
        if await Outbox.shared.all().contains(where: { $0.event_id == event.event_id }) {
            return Auth.load() == nil ? .signedOut : .waiting
        }
        return lastOutcomes[event.event_id] ?? .saved(nil)
    }

    /// Everything waiting, in order, until the network or the server says stop. A second call while one is sending
    /// (a burst of notifications, each its own shortcut) waits for it: that one also takes what arrived meanwhile.
    func flush() async {
        if flushing {
            await withCheckedContinuation { waiters.append($0) }
            return
        }
        flushing = true
        await drain()
        flushing = false
        let waiting = waiters
        waiters = []
        waiting.forEach { $0.resume() }
    }

    /// A completed trip has its own durable local file. Do not copy it into the general outbox
    /// (which can evict entries). Only a receipt with a memory ID permits deletion by the caller.
    func sendCompletedTrip(_ event: DeviceEvent, clientID: String) async -> Outcome {
        guard event.capability == "phone.track", event.type == "completed" else {
            return .refused("Tipo de trayecto incorrecto.")
        }
        return await sendConfirmedObservation(event, clientID: clientID)
    }

    /// The caller tracks progress and advances only after a real receipt.
    func sendConfirmedObservation(_ event: DeviceEvent, clientID: String) async -> Outcome {
        guard ["phone.track", "phone.visit", "phone.photos", "phone.visual"].contains(event.capability), event.type == "completed" else {
            return .refused("Tipo de observación incorrecto.")
        }
        switch await post(event, expectedClient: clientID) {
        case .ok(let answer):
            guard let saved = answer["saved"] as? Bool else { return .waiting }
            guard saved else { return .refused(answer["reason"] as? String ?? "no guardado") }
            guard let id = answer["memory_id"] as? String, !id.isEmpty else { return .waiting }
            return .saved(answer["text"] as? String)
        case .later: return .waiting
        case .refused(let why), .off(let why): return .refused(why)
        case .signedOut: return .signedOut
        }
    }

    /// What the server answered to an event sent straight, never through the Outbox: Apple Health (HealthSync), whose
    /// HealthKit anchor keeps what was not sent yet. The answer's numbers by name ("added", "pending_days").
    enum Direct: Equatable {
        case ok([String: Int])
        case later
        /// The server will never take this event as it is.
        case refused(String)
        /// The server takes no event of this capability from this sign-in now: nothing else should be tried.
        case off(String)
        case signedOut
    }

    func sendDirect(_ event: DeviceEvent) async -> Direct {
        switch await post(event) {
        case .ok(let answer):
            var numbers: [String: Int] = [:]
            for (name, value) in answer {
                if let number = value as? NSNumber { numbers[name] = number.intValue }
            }
            return .ok(numbers)
        case .later: return .later
        case .refused(let why): return .refused(why)
        case .off(let why): return .off(why)
        case .signedOut: return .signedOut
        }
    }

    private func drain() async {
        var tried = Set<String>()
        while let event = await Outbox.shared.all().first(where: { !tried.contains($0.event_id) }) {
            tried.insert(event.event_id)
            switch await post(event) {
            case .ok(let answer):
                await Outbox.shared.remove(event.event_id)
                let text = answer["text"] as? String
                let grouped = answer["grouped"] as? Bool ?? false
                let saved = answer["saved"] as? Bool ?? true
                remember(event.event_id, saved ? .saved(text) : .refused(answer["reason"] as? String ?? "no guardado"))
                Journal.add(Journal.line(for: event, text: text, grouped: grouped, saved: saved), ok: saved)
            case .refused(let why), .off(let why):
                await Outbox.shared.remove(event.event_id)
                remember(event.event_id, .refused(why))
                Journal.add("No guardado (\(Journal.what(event))): \(why)", ok: false)
            case .later, .signedOut:
                return
            }
        }
    }

    private func remember(_ eventID: String, _ outcome: Outcome) {
        lastOutcomes[eventID] = outcome
        if lastOutcomes.count > 50 { lastOutcomes.removeAll() }
    }

    private func matchesTripSession(_ event: DeviceEvent, client: String) -> Bool {
        guard let session = Auth.load(), session.clientID == client,
              Config.hasCapability(event.capability, in: session.scope),
              let data = Keychain.read("device_id"),
              String(data: data, encoding: .utf8) == event.device_id else { return false }
        return true
    }

    private func post(_ event: DeviceEvent, again: Bool = false, expectedClient: String? = nil) async -> Posted {
        if let expectedClient, !matchesTripSession(event, client: expectedClient) { return .signedOut }
        let token: String
        do { token = try await TokenStore.shared.access() } catch AuthError.signedOut { return .signedOut } catch {
            return .later
        }
        if let expectedClient, !matchesTripSession(event, client: expectedClient) { return .signedOut }
        var request = URLRequest(url: Config.url(Config.eventsPath), timeoutInterval: 15)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.httpBody = try? JSONEncoder().encode(event)
        let result = try? await URLSession.shared.data(for: request)
        guard let data = result?.0, let status = (result?.1 as? HTTPURLResponse)?.statusCode else { return .later }
        let answer = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        switch status {
        case 200:
            return .ok(answer)
        case 401:
            // The access token ended or the server forgot it: one refresh, and once more.
            if !again {
                if let expectedClient, !matchesTripSession(event, client: expectedClient) { return .signedOut }
                if (try? await TokenStore.shared.refresh()) != nil {
                    return await post(event, again: true, expectedClient: expectedClient)
                }
            }
            return Auth.load() == nil ? .signedOut : .later
        case 429, 500...:
            return .later
        case 403:
            return .off(answer["detail"] as? String ?? answer["error"] as? String ?? "HTTP 403")
        default:
            let detail = answer["detail"] as? String ?? answer["error"] as? String ?? "HTTP \(status)"
            return .refused(detail)
        }
    }
}

/// The last things sent, for the app's screen: what the server said, never a notification's own words.
enum Journal {
    struct Line: Codable, Identifiable {
        var id = UUID()
        var date: Date
        var text: String
        var ok: Bool
    }

    private static let key = "journal"
    static let changed = Notification.Name("INFINITOJournalChanged")

    static func lines() -> [Line] {
        guard let data = UserDefaults.standard.data(forKey: key) else { return [] }
        return (try? JSONDecoder().decode([Line].self, from: data)) ?? []
    }

    static func add(_ text: String, ok: Bool) {
        let lines = Array(([Line(date: Date(), text: text, ok: ok)] + lines()).prefix(30))
        if let data = try? JSONEncoder().encode(lines) { UserDefaults.standard.set(data, forKey: key) }
        NotificationCenter.default.post(name: changed, object: nil)
    }

    static func clear() {
        UserDefaults.standard.removeObject(forKey: key)
        NotificationCenter.default.post(name: changed, object: nil)
    }

    static func what(_ event: DeviceEvent) -> String {
        switch event.capability {
        case "note": return "nota"
        case "phone.motion": return "movimiento"
        case "phone.notifications": return "notificación"
        case "phone.health": return "Apple Salud"
        default: return event.capability
        }
    }

    static func line(for event: DeviceEvent, text: String?, grouped: Bool, saved: Bool) -> String {
        if !saved { return "No guardada: parecía un código o un secreto (\(what(event)))." }
        if grouped {
            if case .string(let app)? = event.payload["app"] {
                return "Notificación de \(app): en espera de su conversación."
            }
            return "Notificación en espera de su conversación."
        }
        return text ?? "Guardado (\(what(event)))."
    }
}
