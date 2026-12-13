import SwiftUI
import UIKit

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
    @ObservedObject var trip: TripWatcher
    let authorized: Bool

    var body: some View {
        if authorized {
            Button("Guardar mi ubicación actual") { location.capture() }
                .disabled(location.busy || trip.recording || trip.awaitingPermission)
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

private struct TripReadout: View {
    @ObservedObject var trip: TripWatcher
    @ObservedObject var location: LocationWatcher
    let authorized: Bool

    var body: some View {
        if authorized {
            if trip.recording {
                LabeledContent("Posiciones", value: "\(trip.sampleCount)")
                Button("Finalizar trayecto") { trip.finish() }
            } else if trip.awaitingPermission {
                ProgressView()
                Button("Cancelar inicio", role: .cancel) { trip.cancelStart() }
            } else if trip.pending {
                LabeledContent("Posiciones pendientes", value: "\(trip.sampleCount)")
                Button("Guardar trayecto en INFINITO") { Task { await trip.send() } }
                    .disabled(trip.sending)
                Button("Descartar trayecto local", role: .destructive) { trip.discard() }
                    .disabled(trip.sending)
            } else {
                Button("Iniciar trayecto") { trip.start() }
                    .disabled(location.busy || trip.storageBlocked)
            }
        } else {
            Text("Para autorizar trayectos, envía antes los eventos pendientes, sal y vuelve a entrar.")
                .font(.callout).foregroundStyle(.secondary)
        }
        if trip.sending { ProgressView() }
        if let status = trip.status { Text(status).font(.callout).foregroundStyle(.secondary) }
    }
}

private struct HealthSyncReadout: View {
    @ObservedObject var sync: HealthSync
    let authorized: Bool
    @State private var confirmErase = false

    var body: some View {
        if authorized {
            Toggle("Enviar Apple Salud a mi memoria", isOn: Binding(get: { sync.enabled }, set: { on in
                Task { @MainActor in if on { await sync.enable() } else { sync.disable() } }
            }))
            if sync.enabled {
                if sync.running { ProgressView() }
                LabeledContent("Muestras enviadas", value: sync.sent.formatted())
                when("Última muestra leída en Salud", sync.lastRead)
                when("Último envío confirmado", sync.lastConfirmed)
                when("Última muestra guardada en tu memoria", sync.lastStored)
                if sync.pendingTypes > 0 {
                    LabeledContent("Tipos por enviar la primera vez", value: sync.pendingTypes.formatted())
                }
                if sync.held > 0 {
                    LabeledContent("Muestras que aún no han terminado", value: sync.held.formatted())
                }
                if sync.skipped > 0 {
                    LabeledContent("Muestras que el servidor no acepta", value: sync.skipped.formatted())
                }
                when("Última pasada", sync.lastRun)
                Button("Enviar ahora") { Task { await sync.run(only: nil) } }
                    .disabled(sync.running)
            }
            if let status = sync.status {
                Text(status).font(.caption).foregroundStyle(.secondary)
            }
            ForEach(sync.blocked.keys.sorted(), id: \.self) { identifier in
                Text("\(HealthCatalog.all.first { $0.identifier == identifier }?.title ?? identifier): " +
                     (sync.blocked[identifier] ?? ""))
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let settings = URL(string: UIApplication.openSettingsURLString) {
                Link("Elegir qué datos puede leer INFINITO", destination: settings)
            }
            Button("Borrar de mi memoria lo enviado de Salud", role: .destructive) { confirmErase = true }
                .disabled(sync.running)
                .confirmationDialog("¿Borrar de tu memoria las muestras y los resúmenes diarios de Apple Salud " +
                                    "enviados desde este iPhone?", isPresented: $confirmErase,
                                    titleVisibility: .visible) {
                    Button("Borrar", role: .destructive) { Task { await sync.erase() } }
                }
        } else {
            Text("Para enviar Apple Salud a tu memoria, envía antes los eventos pendientes, sal y vuelve a entrar.")
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private func when(_ title: String, _ date: Date?) -> some View {
        if let date { LabeledContent(title, value: date.formatted(date: .abbreviated, time: .shortened)) }
    }
}

private struct VisitReadout: View {
    @ObservedObject var visits: VisitWatcher
    let authorized: Bool

    var body: some View {
        if authorized {
            if visits.enabled {
                LabeledContent("Detección", value: visits.monitoring ? "Activada" : "En pausa")
                if !visits.monitoring {
                    Button("Autorizar ubicación siempre") { visits.requestPermission() }
                }
                LabeledContent("Visitas pendientes", value: "\(visits.waiting)")
                if visits.waiting > 0 {
                    Button("Enviar visitas pendientes") { Task { await visits.flush() } }
                        .disabled(visits.sending)
                }
                Button("Desactivar y borrar pendientes", role: .destructive) { _ = visits.disable() }
            } else {
                Button("Activar detección de visitas") { visits.enable() }
            }
        } else {
            Text("Para autorizar visitas, envía antes los eventos pendientes, sal y vuelve a entrar.")
                .font(.callout).foregroundStyle(.secondary)
        }
        if visits.sending { ProgressView() }
        if let status = visits.status { Text(status).font(.callout).foregroundStyle(.secondary) }
    }
}

private struct TripSignOut: View {
    @EnvironmentObject private var model: AppModel
    @ObservedObject var trip: TripWatcher
    @ObservedObject var visits: VisitWatcher

    var body: some View {
        Button("Salir", role: .destructive) { Task { await model.signOut() } }
            .disabled(trip.sending || visits.sending)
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
                LocationReadout(location: model.location, trip: model.trip, authorized: model.placeAuthorized)
            } header: {
                Text("Ubicación")
            } footer: {
                Text("Solo cuando pulses el botón: envía a tu memoria una posición, su hora y precisión. "
                     + "No inicia rutas ni pide acceso permanente. Puedes revocar el permiso en Ajustes o Apps.")
            }

            Section {
                TripReadout(trip: model.trip, location: model.location, authorized: model.trackAuthorized)
            } header: {
                Text("Trayectos GPS")
            } footer: {
                Text("Solo registra un trayecto que inicies tú, hasta dos horas, incluso con pantalla bloqueada "
                     + "si iOS lo permite. Las posiciones quedan en el iPhone hasta que pulses Guardar. "
                     + "Si cierras la app, recupera lo registrado sin continuar automáticamente.")
            }

            Section {
                VisitReadout(visits: model.visits, authorized: model.visitAuthorized)
            } header: {
                Text("Visitas automáticas")
            } footer: {
                Text("Desactivado de inicio. Si lo activas y concedes Siempre, iOS detecta estancias "
                     + "aproximadas incluso en segundo plano. Se guardan visitas completas al volver a abrir "
                     + "la app; las horas pueden llegar con retraso. Desactivar borra las pendientes locales, "
                     + "no los recuerdos ya enviados ni un envío que esté en curso.")
            }

            Section {
                NavigationLink("Consultar fototeca") { PhotoAccessView() }
            } header: {
                Text("Fotos")
            } footer: {
                Text("Explora fechas y lugares, lee texto y elige qué datos guardar en tu memoria.")
            }

            Section {
                HealthSyncReadout(sync: model.health, authorized: model.healthAuthorized)
                NavigationLink("Ver mis datos de Salud") { HealthExplorerView() }
            } header: {
                Text("Apple Salud")
            } footer: {
                Text("Se enciende una vez y sigue solo, también si sales y vuelves a entrar: la primera vez envía " +
                     "toda la historia; después, cada cambio, cuando iOS despierta la app en segundo plano (algunos " +
                     "datos, como los pasos, como mucho una vez por hora). No es tiempo real y no sigue si cierras " +
                     "la app deslizándola: vuelve al abrirla. Con el iPhone bloqueado Salud no se puede leer y sigue " +
                     "al desbloquearlo. Al apagarlo se detiene el envío; lo enviado sigue en tu memoria hasta que " +
                     "lo borres.")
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
                Text("Solo habla con infinitomemory.com. Del movimiento, manda las "
                     + "sacudidas, el tiempo y la posición; de una ubicación solicitada, coordenadas y precisión; "
                     + "de un trayecto voluntario, hasta 120 posiciones muestreadas; "
                     + "de visitas activadas, coordenadas aproximadas, llegada y salida; "
                     + "de una nota, lo que dijiste; de una notificación, lo que "
                     + "le pase tu atajo. El servidor escribe las palabras de cada recuerdo y dice que lo vio el "
                     + "iPhone. Los trayectos se pueden enviar dentro de las 24 horas desde su inicio; los demás eventos esperan hasta 7 días.")
                    .font(.callout)
            } header: {
                Text("Qué envío")
            }

            Section {
                TripSignOut(trip: model.trip, visits: model.visits)
            } footer: {
                Text("Salir borra del iPhone el permiso, el trayecto local y lo que espera. Lo que ya está en tu memoria se queda. Para "
                     + "quitarle el permiso también en el servidor, desconecta el iPhone en tu página Apps.")
            }
        }
        .refreshable { await model.sendWaiting() }
    }

    static let positions = ["face_up": "boca arriba", "face_down": "boca abajo", "upright": "de pie",
                            "on_side": "de lado", "tilted": "inclinado", "unknown": "—"]
}
