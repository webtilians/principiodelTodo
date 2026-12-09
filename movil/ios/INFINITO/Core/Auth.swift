import AuthenticationServices
import Foundation
import UIKit

/// The app's tokens, as the server's /token gives them: an access token for an hour and a refresh token that changes
/// with each use.
struct Tokens: Codable {
    var access: String
    var refresh: String
    var expires: Date
    var clientID: String
    var scope: String
}

enum AuthError: LocalizedError {
    case cancelled
    case signedOut
    case server(String)
    case badAnswer

    var errorDescription: String? {
        switch self {
        case .cancelled: return "Has cancelado la entrada."
        case .signedOut: return "No has entrado en INFINITO."
        case .server(let why): return "El servidor dice: \(why)"
        case .badAnswer: return "El servidor ha contestado algo que la app no entiende."
        }
    }
}

/// Signing in: the app registers itself (OAuth dynamic registration) as a device of the capabilities it has, sends the
/// person to INFINITO's own sign-in page in the system's browser, and changes the code it gets back, with PKCE, for its
/// tokens. The app never sees the person's password.
enum Auth {
    static func load() -> Tokens? {
        Keychain.read("tokens").flatMap { try? JSONDecoder().decode(Tokens.self, from: $0) }
    }

    static func save(_ tokens: Tokens) {
        if let data = try? JSONEncoder().encode(tokens) { Keychain.write(data, "tokens") }
    }

    /// Signing out forgets the tokens, the client and the device id, and what was waiting to be sent.
    static func signOut() async {
        Keychain.delete("tokens")
        Keychain.delete("client_id")
        Keychain.delete("device_id")
        await Outbox.shared.clear()
        Journal.clear()
    }

    @MainActor
    static func signIn() async throws {
        let clientID = try await register()
        let verifier = PKCE.random(bytes: 48)
        let state = PKCE.random(bytes: 16)
        var asking = URLComponents(url: Config.url("/authorize"), resolvingAgainstBaseURL: false)!
        asking.queryItems = [
            URLQueryItem(name: "response_type", value: "code"),
            URLQueryItem(name: "client_id", value: clientID),
            URLQueryItem(name: "redirect_uri", value: Config.redirectURI),
            URLQueryItem(name: "code_challenge", value: PKCE.challenge(for: verifier)),
            URLQueryItem(name: "code_challenge_method", value: "S256"),
            URLQueryItem(name: "state", value: state),
            URLQueryItem(name: "scope", value: Config.scope),
        ]
        let back = try await BrowserSignIn().open(asking.url!)
        let items = URLComponents(url: back, resolvingAgainstBaseURL: false)?.queryItems ?? []
        let value = { (name: String) in items.first { $0.name == name }?.value }
        if let error = value("error") { throw AuthError.server(value("error_description") ?? error) }
        guard value("state") == state, let code = value("code") else { throw AuthError.badAnswer }
        let tokens = try await exchange([
            "grant_type": "authorization_code", "code": code, "redirect_uri": Config.redirectURI,
            "client_id": clientID, "code_verifier": verifier,
        ], clientID: clientID)
        save(tokens)
    }

    /// The app's OAuth client: registered once, then reused.
    private static func register() async throws -> String {
        if let data = Keychain.read("client_id"), let id = String(data: data, encoding: .utf8), !id.isEmpty {
            return id
        }
        var request = URLRequest(url: Config.url("/register"), timeoutInterval: 20)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "client_name": Config.clientName, "redirect_uris": [Config.redirectURI],
            "token_endpoint_auth_method": "none", "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"], "scope": Config.scope,
        ])
        let (data, response) = try await URLSession.shared.data(for: request)
        let answer = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        guard (response as? HTTPURLResponse)?.statusCode == 201 || (response as? HTTPURLResponse)?.statusCode == 200,
              let id = answer?["client_id"] as? String else {
            throw AuthError.server((answer?["error_description"] as? String) ?? "no se pudo registrar la app")
        }
        Keychain.write(Data(id.utf8), "client_id")
        return id
    }

    /// /token, for a code or a refresh.
    static func exchange(_ form: [String: String], clientID: String, fallbackScope: String = Config.scope) async throws -> Tokens {
        var request = URLRequest(url: Config.url("/token"), timeoutInterval: 20)
        request.httpMethod = "POST"
        request.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        var body = URLComponents()
        body.queryItems = form.map { URLQueryItem(name: $0.key, value: $0.value) }
        request.httpBody = Data((body.percentEncodedQuery ?? "").replacingOccurrences(of: "+", with: "%2B").utf8)
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let answer = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        guard status == 200, let access = answer?["access_token"] as? String,
              let refresh = answer?["refresh_token"] as? String else {
            if status == 400 || status == 401 { throw AuthError.signedOut }
            throw AuthError.server((answer?["error_description"] as? String) ?? "HTTP \(status)")
        }
        let seconds = (answer?["expires_in"] as? Double) ?? 3600
        return Tokens(access: access, refresh: refresh, expires: Date().addingTimeInterval(seconds),
                      clientID: clientID, scope: (answer?["scope"] as? String) ?? fallbackScope)
    }
}

/// Hands out the access token, refreshing it when it is about to end. One refresh at a time: the refresh token works
/// once, so two at once would leave the app signed out.
actor TokenStore {
    static let shared = TokenStore()
    private var refreshing: Task<Tokens, Error>?

    func access() async throws -> String {
        guard let tokens = Auth.load() else { throw AuthError.signedOut }
        if tokens.expires > Date().addingTimeInterval(60) { return tokens.access }
        return try await refresh().access
    }

    /// After a 401: the token the server refused is replaced, whatever its time said.
    func refresh() async throws -> Tokens {
        if let running = refreshing { return try await running.value }
        guard let old = Auth.load() else { throw AuthError.signedOut }
        let task = Task { () throws -> Tokens in
            try await Auth.exchange(["grant_type": "refresh_token", "refresh_token": old.refresh,
                                     "client_id": old.clientID], clientID: old.clientID, fallbackScope: old.scope)
        }
        refreshing = task
        defer { refreshing = nil }
        do {
            let fresh = try await task.value
            // A refresh that completes after sign-out must not restore the former session.
            guard let current = Auth.load(), current.clientID == old.clientID,
                  current.refresh == old.refresh else { throw AuthError.signedOut }
            Auth.save(fresh)
            return fresh
        } catch AuthError.signedOut {
            if let current = Auth.load(), current.clientID == old.clientID,
               current.refresh == old.refresh { Keychain.delete("tokens") }  // the server let this sign-in go (disconnected on the Apps page, or expired)
            throw AuthError.signedOut
        }
    }
}

/// INFINITO's sign-in page in a private browser session: nothing of it stays in Safari, and iOS asks no extra question.
@MainActor
final class BrowserSignIn: NSObject, ASWebAuthenticationPresentationContextProviding {
    private var session: ASWebAuthenticationSession?

    func open(_ url: URL) async throws -> URL {
        try await withCheckedThrowingContinuation { continuation in
            let session = ASWebAuthenticationSession(url: url, callbackURLScheme: Config.callbackScheme) { back, error in
                if let back {
                    continuation.resume(returning: back)
                } else if let error = error as? ASWebAuthenticationSessionError, error.code == .canceledLogin {
                    continuation.resume(throwing: AuthError.cancelled)
                } else {
                    continuation.resume(throwing: error ?? AuthError.badAnswer)
                }
            }
            session.presentationContextProvider = self
            session.prefersEphemeralWebBrowserSession = true
            self.session = session
            if !session.start() { continuation.resume(throwing: AuthError.badAnswer) }
        }
    }

    func presentationAnchor(for session: ASWebAuthenticationSession) -> ASPresentationAnchor {
        UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .flatMap { $0.windows }
            .first { $0.isKeyWindow } ?? ASPresentationAnchor()
    }
}
