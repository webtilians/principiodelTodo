import AppIntents
import Foundation

/// «Anotar en INFINITO»: what the person says to Siri, types, or passes from the share sheet through a shortcut, kept
/// in their memory as their own words (a note, origin declared). The server's filter refuses a secret in it.
struct NoteIntent: AppIntent {
    static let title: LocalizedStringResource = "Anotar en INFINITO"
    static let description = IntentDescription(
        "Guarda en tu memoria de INFINITO lo que digas o escribas, como dicho por ti.")
    static let openAppWhenRun = false

    @Parameter(title: "Texto", requestValueDialog: "¿Qué quieres que recuerde?")
    var text: String

    static var parameterSummary: some ParameterSummary {
        Summary("Anotar \(\.$text) en INFINITO")
    }

    func perform() async throws -> some IntentResult & ProvidesDialog {
        let words = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !words.isEmpty else { return .result(dialog: "No me has dicho nada que anotar.") }
        let outcome = await Sender.shared.send(DeviceEvent.note(words))
        return .result(dialog: "\(outcome.spoken)")
    }
}

/// «Mandar notificación a INFINITO»: for the person's iOS 27 automation «When I receive a notification from…», which
/// passes on the notification's parts. The app signs it with its own sign-in from the Keychain (no send key in the
/// shortcut), keeps it if there is no network, and the server joins a conversation's notifications into one memory.
struct NotificationIntent: AppIntent {
    static let title: LocalizedStringResource = "Mandar notificación a INFINITO"
    // One literal: IntentDescription takes a localizable literal, not a String built with +.
    static let description = IntentDescription("Para la automatización «Al recibir una notificación»: manda a tu memoria de qué app es, de quién y, si quieres, qué dice. Si parece un código o una clave, INFINITO no la guarda.")
    static let openAppWhenRun = false

    @Parameter(title: "App", description: "El nombre de la app, por ejemplo WhatsApp.")
    var app: String

    @Parameter(title: "Título", description: "El título de la notificación: el chat o quien la manda.")
    var heading: String?

    @Parameter(title: "Subtítulo")
    var subheading: String?

    @Parameter(title: "Texto", description: "Déjalo vacío si no quieres que se guarde lo que dice.")
    var message: String?

    static var parameterSummary: some ParameterSummary {
        Summary("Mandar la notificación de \(\.$app) a INFINITO") {
            \.$heading
            \.$subheading
            \.$message
        }
    }

    func perform() async throws -> some IntentResult {
        let name = app.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return .result() }
        _ = await Sender.shared.send(DeviceEvent.notification(app: name, title: heading, subtitle: subheading,
                                                              text: message))
        return .result()
    }
}

/// What Siri knows without the person setting anything up.
struct InfinitoShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: NoteIntent(),
                    phrases: ["Anota en \(.applicationName)", "Recuerda en \(.applicationName)",
                              "Guarda en \(.applicationName)"],
                    shortTitle: "Anotar",
                    systemImageName: "square.and.pencil")
    }
}
