import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        NavigationStack {
            Group {
                if model.signedIn { SignedInView() } else { WelcomeView() }
            }
            .navigationTitle("INFINITO")
            .alert("No se pudo", isPresented: Binding(get: { model.problem != nil },
                                                      set: { if !$0 { model.problem = nil } })) {
                Button("Vale", role: .cancel) {}
            } message: {
                Text(model.problem ?? "")
            }
        }
        .task { await model.refresh() }
    }
}

private struct WelcomeView: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        List {
            Section {
                Text("Este iPhone puede contarle a tu memoria de INFINITO lo que tú decidas: lo que le dictes, las "
                     + "notificaciones que le pase un atajo tuyo, cómo se mueve y dónde está cuando tú se lo pidas.")
                Text("La app solo añade a tu memoria. Nunca la lee, no puede borrar nada ni abrir tu bóveda, y "
                     + "cada sentido empieza apagado.")
                    .foregroundStyle(.secondary)
            }
            Section {
                Button {
                    Task { await model.signIn() }
                } label: {
                    HStack {
                        Text("Entrar en INFINITO")
                        Spacer()
                        if model.busy { ProgressView() }
                    }
                }
                .disabled(model.busy)
            } footer: {
                Text("Entras en la página de INFINITO, con tu contraseña. La app no la ve: solo recibe un permiso "
                     + "para añadir lo que mide.")
            }
        }
    }
}

/// The live count while the phone moves: the watcher belongs to the model, and is observed here.
private struct MotionReadout: View {
    @ObservedObject var motion: MotionWatcher

    var body: some View {
        LabeledContent("Sacudidas", value: "\(motion.shakes)")
        LabeledContent("Posición", value: SignedInView.positions[motion.lastPosition] ?? "—")
    }
}

private struct LocationReadout: View {
    @ObservedObject var location: LocationWatcher
    let authorized: Bool

    var body: some View {
        if authorized {
            Button("Guardar mi ubicación actual") { location.capture() }
                .disabled(location.busy)
            if location.busy {
                ProgressView()
                Button("Cancelar", role: .cancel) { location.cancel() }
            }
            if let status = location.status {
                Text(status).font(.callout).foregroundStyle(.secondary)
            }
        } else {
            Text("Para autorizar la ubicación en una instalación anterior, envía primero lo que espera, "
                 + "sal de INFINITO y vuelve a entrar. Salir elimina los envíos pendientes.")
                .font(.callout).foregroundStyle(.secondary)
        }
    }
}

private struct SignedInView: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        List {
            Section {
                Toggle("Movimiento", isOn: $model.motionOn)
                if model.motionOn {
                    MotionReadout(motion: model.motion)
                }
            } header: {
                Text("Sentidos")
            } footer: {
                Text("Con la app abierta, cuenta las sacudidas y cómo queda el iPhone al pararse, y manda ese "
                     + "resumen cuando se queda quieto.")
            }

            Section {
                LocationReadout(location: model.location, authorized: model.placeAuthorized)
            } header: {
                Text("Ubicación")
            } footer: {
                Text("Solo cuando pulses el botón: envía a tu memoria una posición, su hora y precisión. "
                     + "No registra rutas ni pide acceso permanente. Puedes revocar el permiso en Ajustes o Apps.")
            }

            Section {
                Text("«Oye Siri, anota en INFINITO…» guarda lo que digas, como dicho por ti.")
                Text("En Atajos, la automatización «Al recibir una notificación» puede usar la acción «Mandar "
                     + "notificación a INFINITO». No hace falta la clave de envío.")
            } header: {
                Text("Siri y Atajos")
            }

            Section {
                if model.journal.isEmpty {
                    Text("Aún no has mandado nada.").foregroundStyle(.secondary)
                }
                ForEach(model.journal) { line in
                    VStack(alignment: .leading, spacing: 4) {
                        Text(line.text).foregroundStyle(line.ok ? .primary : .secondary)
                        Text(line.date, style: .relative).font(.caption).foregroundStyle(.secondary)
                    }
                }
                if model.waiting > 0 {
                    Button("Mandar ahora lo que espera (\(model.waiting))") {
                        Task { await model.sendWaiting() }
                    }
                }
            } header: {
                Text("Últimos envíos")
            }

            Section {
                Text("Solo habla con infinitomemory.com. Manda resúmenes, nunca lecturas: del movimiento, las "
                     + "sacudidas, el tiempo y la posición; de una ubicación solicitada, coordenadas y precisión; "
                     + "de una nota, lo que dijiste; de una notificación, lo que "
                     + "le pase tu atajo. El servidor escribe las palabras de cada recuerdo y dice que lo vio el "
                     + "iPhone. Lo que no se puede mandar espera en el iPhone hasta 7 días.")
                    .font(.callout)
            } header: {
                Text("Qué envío")
            }

            Section {
                Button("Salir", role: .destructive) {
                    Task { await model.signOut() }
                }
            } footer: {
                Text("Salir borra del iPhone el permiso y lo que espera. Lo que ya está en tu memoria se queda. Para "
                     + "quitarle el permiso también en el servidor, desconecta el iPhone en tu página Apps.")
            }
        }
        .refreshable { await model.sendWaiting() }
    }

    static let positions = ["face_up": "boca arriba", "face_down": "boca abajo", "upright": "de pie",
                            "on_side": "de lado", "tilted": "inclinado", "unknown": "—"]
}
