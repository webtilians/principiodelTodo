import Foundation

/// Where the app talks to and what it asks for. It talks only to the person's INFINITO server: no analytics, crash
/// reporting, maps or ads (invariant 4 of the iPhone dossier).
enum Config {
    static let server = URL(string: "https://infinitomemory.com")!
    static let clientName = "INFINITO para iPhone"
    /// The sign-in comes back to the app through this scheme; ASWebAuthenticationSession catches it, so no other app
    /// sees the code, and PKCE makes a stolen code useless anyway.
    static let callbackScheme = "com.infinitomemory.app"
    static let redirectURI = "com.infinitomemory.app:/oauth"
    static let eventsPath = "/api/devices/v1/events"
    /// What this app can send, one device scope each (remote_device_api.py). The person can switch each one off on
    /// their Apps page, and the server refuses whatever this list does not name.
    static let capabilities = ["phone.motion", "note", "phone.notifications", "phone.place", "phone.track", "phone.visit",
                               "phone.health", "phone.photos", "phone.visual", "phone.visual.request"]

    static var scope: String {
        (["infinito:device"] + capabilities.map { "infinito:device:\($0)" }).joined(separator: " ")
    }

    /// Existing installations must explicitly authorize the new capability.
    static func hasCapability(_ capability: String, in scope: String) -> Bool {
        let grants = Set(scope.split(whereSeparator: { $0.isWhitespace }).map(String.init))
        return grants.contains("infinito:device") && grants.contains("infinito:device:" + capability)
    }

    static func url(_ path: String) -> URL {
        URL(string: server.absoluteString + path)!
    }
}
