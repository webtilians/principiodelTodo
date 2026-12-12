import Foundation
import UIKit

/// Temporary delivery only. The local switch is tied to the current OAuth client, not just the installation.
actor OnDemandPhotos {
    static let shared = OnDemandPhotos()
    private static let consentKey = "photo_on_demand_client"
    private var running = false
    private var pushToken: String?

    nonisolated static func enabled() -> Bool {
        guard let session = Auth.load(),
              Config.hasCapability("phone.visual.request", in: session.scope),
              PhotoHistory.allowed() else { return false }
        return UserDefaults.standard.string(forKey: consentKey) == session.clientID
    }

    nonisolated static func setEnabled(_ enabled: Bool) {
        if enabled, let session = Auth.load(), PhotoHistory.allowed(),
           Config.hasCapability("phone.visual.request", in: session.scope) {
            UserDefaults.standard.set(session.clientID, forKey: consentKey)
        } else {
            UserDefaults.standard.removeObject(forKey: consentKey)
        }
    }

    private func post(_ fields: [String: Any], client: String, requiresConsent: Bool = true,
                      retry: Bool = true) async throws -> [String: Any] {
        func permitted() -> Bool {
            Auth.load()?.clientID == client && (!requiresConsent || Self.enabled())
        }
        guard permitted() else { throw PhotoIssue.session }
        let token = try await TokenStore.shared.access()
        guard permitted() else { throw PhotoIssue.session }
        var body = fields
        body["device_id"] = Keychain.deviceID
        var req = URLRequest(url: Config.url("/api/devices/v1/photo-requests"), timeoutInterval: 8)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("Bearer " + token, forHTTPHeaderField: "Authorization")
        req.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await URLSession.shared.data(for: req)
        guard permitted(), let http = response as? HTTPURLResponse else { throw PhotoIssue.session }
        if http.statusCode == 401, retry {
            _ = try await TokenStore.shared.refresh()
            return try await post(fields, client: client, requiresConsent: requiresConsent, retry: false)
        }
        guard http.statusCode == 200,
              let answer = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw PhotoIssue.refused
        }
        return answer
    }

    func register(_ data: Data) async {
        pushToken = data.map { String(format: "%02x", $0) }.joined()
        await registerPush()
    }

    func registerPush() async {
        guard Self.enabled(), let session = Auth.load(), let pushToken else { return }
        _ = try? await post(["action": "register_push", "token": pushToken], client: session.clientID)
    }

    func disable() async {
        Self.setEnabled(false)
        guard let session = Auth.load() else { return }
        _ = try? await post(["action": "unregister_push"], client: session.clientID, requiresConsent: false)
    }

    /// The push and the foreground timer both call this; at most one transfer runs per phone.
    /// No images enter the outbox or a local copy. Missing iCloud-only assets are counted as skipped.
    func run() async -> Bool {
        guard !running, Self.enabled(), let session = Auth.load() else { return false }
        running = true
        defer { running = false }
        let client = session.clientID
        do {
            let response = try await post(["action": "poll"], client: client)
            guard let job = response["request"] as? [String: Any],
                  let id = job["request_id"] as? String, let lo = job["lower"] as? Double,
                  let hi = job["upper"] as? Double, let limit = job["limit"] as? Int,
                  (1...50).contains(limit), lo < hi else { return false }
            let reader = PhotoHistory()
            let entries = try await reader.scan(from: Date(timeIntervalSince1970: lo),
                                                to: Date(timeIntervalSince1970: hi))
            let eligible = entries.filter { $0.canSend }
            let already = Set((job["images"] as? [[String: Any]] ?? []).compactMap { $0["ref"] as? String })
            var skipped = 0
            for item in eligible.prefix(limit) {
                try Task.checkCancellation()
                guard Self.enabled(), Auth.load()?.clientID == client else { throw PhotoIssue.session }
                let ref = String(PhotoEntry.digest(client + ":" + item.id).prefix(16))
                if already.contains(ref) { continue }
                let event: DeviceEvent
                do { event = try await reader.visualEvent(item, client: client) }
                catch {
                    if Task.isCancelled || !Self.enabled() { throw PhotoIssue.session }
                    skipped += 1
                    continue
                }
                guard case .string(let jpeg)? = event.payload["jpeg"] else { skipped += 1; continue }
                _ = try await post(["action": "upload", "request_id": id, "ref": ref,
                                    "created_at": event.observed_to, "jpeg": jpeg], client: client)
            }
            _ = try await post(["action": "finish", "request_id": id, "skipped": skipped,
                                "truncated": eligible.count > limit], client: client)
            return true
        } catch { return false }
    }
}
