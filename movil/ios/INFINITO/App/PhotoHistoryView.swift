import SwiftUI
import Photos

struct PhotoHistoryView: View {
    @Environment(\.scenePhase) private var phase
    @State private var reader = PhotoHistory()
    @State private var items: [PhotoEntry] = []
    @State private var search = ""
    @State private var loading = true
    @State private var error: String?
    @State private var revision = 0
    // Here and not in the section: the list empties when the app leaves the screen, and the section with it, but the
    // reason a sending stopped must still be there when the person comes back.
    @State private var sendNotice: String?

    private var matches: [PhotoEntry] {
        let term = search.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !term.isEmpty else { return items }
        return items.filter { item in
            item.title.localizedCaseInsensitiveContains(term)
                || (item.gps?.contains(term) == true)
                || (item.created?.formatted(date: .numeric, time: .omitted).contains(term) == true)
        }
    }

    var body: some View {
        List {
            if loading {
                ProgressView("Leyendo fechas y lugares…")
            } else if let error {
                Text(error)
            } else if items.isEmpty {
                Text("No hay fotos visibles con el permiso actual.")
            } else {
                if search.isEmpty {
                    PhotoTransferSection(items: items, reader: reader, message: $sendNotice)
                    VisualDaySection(items: items, reader: reader)
                }
                Section {
                    ForEach(matches) { item in
                        NavigationLink {
                            PhotoReviewView(item: item, reader: reader)
                        } label: {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(item.created?.formatted(date: .numeric, time: .shortened) ?? "Sin fecha")
                                Text("\(item.title) · \(item.width) × \(item.height) · \(item.gps ?? "Sin GPS")")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                        }
                    }
                } header: {
                    Text("Historial local · \(items.count) imágenes")
                } footer: {
                    Text("Fechas de creación en la zona horaria del iPhone. Una imagen puede ser recibida o editada.")
                }
            }
        }
        .navigationTitle("Historial de fotos")
        .searchable(text: $search, prompt: "Fecha, tipo o coordenadas")
        .toolbar {
            Button("Actualizar", systemImage: "arrow.clockwise") { revision += 1 }
                .disabled(loading)
        }
        .task(id: revision) {
            guard phase == .active else { return }
            loading = true
            error = nil
            do {
                let snapshot = try await reader.scan()
                try Task.checkCancellation()
                items = snapshot
            } catch {
                if Task.isCancelled { return }
                self.error = error.localizedDescription
            }
            loading = false
        }
        .onChange(of: phase) { _, next in
            if next != .active { items = []; search = ""; loading = true }
            revision += 1
        }
    }
}

/// The date is chosen before sharing; there is no all-library visual upload.
private struct VisualDaySection: View {
    let items: [PhotoEntry]
    let reader: PhotoHistory
    @Environment(\.scenePhase) private var phase
    @State private var day = Date()
    @State private var selection: [PhotoEntry] = []
    @State private var confirm = false
    @State private var sending: Task<Void, Never>?
    @State private var sent = 0
    @State private var total = 0
    @State private var message: String?

    private var matches: [PhotoEntry] {
        items.filter { item in
            guard item.canSend, let created = item.created else { return false }
            return Calendar.current.isDate(created, inSameDayAs: day)
        }
    }

    var body: some View {
        Section {
            if sending != nil {
                ProgressView(value: Double(sent), total: Double(max(1, total)))
                Button("Detener", role: .cancel) { sending?.cancel() }
            } else if let session = Auth.load(), Config.hasCapability("phone.visual", in: session.scope) {
                DatePicker("Día de las fotos", selection: $day, in: ...Date(), displayedComponents: .date)
                Text("\(matches.count) imágenes de ese día")
                Button("Compartir copias de este día") {
                    selection = matches
                    confirm = true
                }
                .disabled(matches.isEmpty || matches.count > 50)
                .confirmationDialog("¿Compartir \(selection.count) imágenes con tus asistentes?", isPresented: $confirm,
                                    titleVisibility: .visible) {
                    Button("Enviar copias JPEG") { start(session.clientID) }
                    Button("Cancelar", role: .cancel) { selection = [] }
                } message: {
                    Text("Solo las imágenes de ese día, cifradas en INFINITO. No los originales. "
                         + "Tus asistentes con permiso de lectura podrán verlas.")
                }
                if matches.count > 50 { Text("Máximo 50 por envío; comparte fotos concretas desde su ficha.") }
            } else {
                Text("Vuelve a iniciar sesión para autorizar el permiso de copias visuales.")
            }
            if let message { Text(message).font(.callout) }
        } header: {
            Text("Visual Memory · un día")
        } footer: {
            Text("No se envían imágenes automáticamente. Puedes detener el envío; las copias ya confirmadas permanecen.")
        }
        .onDisappear { sending?.cancel(); confirm = false; selection = [] }
        .onChange(of: phase) { _, next in
            if next != .active { sending?.cancel(); confirm = false; selection = [] }
        }
    }

    private func start(_ client: String) {
        let chosen = selection
        selection = []
        guard sending == nil, !chosen.isEmpty, chosen.count <= 50, phase == .active else { return }
        sent = 0
        total = chosen.count
        message = nil
        let awake = ScreenAwake.shared
        awake.hold()
        sending = Task { @MainActor in
            defer { sending = nil; awake.release() }
            do {
                for item in chosen {
                    try Task.checkCancellation()
                    guard phase == .active, PhotoHistory.allowed(), Auth.load()?.clientID == client else {
                        throw PhotoIssue.session
                    }
                    let event = try await reader.visualEvent(item, client: client)
                    try Task.checkCancellation()
                    guard phase == .active, PhotoHistory.allowed(), Auth.load()?.clientID == client else {
                        throw PhotoIssue.session
                    }
                    switch await Sender.shared.sendConfirmedObservation(event, clientID: client) {
                    case .saved: sent += 1
                    case .waiting: throw PhotoIssue.offline
                    case .signedOut: throw PhotoIssue.session
                    case .refused(let why):
                        message = "\(sent) de \(total) confirmadas. \(why)"
                        return
                    }
                }
                message = "\(sent) de \(total) copias confirmadas."
            } catch {
                message = "\(sent) de \(total) confirmadas. " + (Task.isCancelled
                    ? "Envío detenido." : error.localizedDescription)
            }
        }
    }
}

private struct PhotoReviewView: View {
    let item: PhotoEntry
    let reader: PhotoHistory
    @Environment(\.scenePhase) private var phase
    @State private var preview: UIImage?
    @State private var analysis: Task<Void, Never>?
    @State private var error: String?
    @State private var text = ""
    @State private var labels = ""
    @State private var includeText = false
    @State private var includeLabels = false
    @State private var analyzed = false
    @State private var visualConfirm = false
    @State private var visualSending: Task<Void, Never>?
    @State private var visualResult: String?
    @State private var sendNotice: String?

    var body: some View {
        List {
            Section {
                if let preview {
                    Image(uiImage: preview).resizable().scaledToFit().frame(maxHeight: 260)
                        .frame(maxWidth: .infinity).accessibilityLabel("Vista previa local")
                }
                LabeledContent("Creación", value: item.created?.formatted() ?? "Sin fecha")
                LabeledContent("Tamaño", value: "\(item.width) × \(item.height) px")
                LabeledContent("Lugar de la imagen", value: item.gps ?? "Sin GPS")
                if let error { Text(error).font(.callout) }
            }
            Section {
                if analysis != nil {
                    ProgressView("Analizando en este iPhone…")
                } else {
                    Button("Leer texto y reconocer objetos") { analyze() }
                }
                if analyzed {
                    if !labels.isEmpty {
                        Text(labels)
                        Toggle("Incluir etiquetas posibles", isOn: $includeLabels)
                    } else { Text("Sin etiquetas de confianza suficiente.") }
                    if !text.isEmpty || includeText {
                        TextField("Revisar texto", text: $text, axis: .vertical)
                            .lineLimit(2...10).autocorrectionDisabled().textInputAutocapitalization(.never)
                        Toggle("Incluir texto revisado", isOn: $includeText)
                    } else { Text("No se reconoció texto.") }
                }
            } header: {
                Text("Análisis local")
            } footer: {
                Text("Las etiquetas de Vision son estimaciones. Revisa el texto y elimina secretos y datos privados. "
                     + "Solo se incluyen los campos que marques, con un máximo de 1.000 caracteres de texto.")
            }
            if item.canSend {
                Section {
                    if visualSending != nil {
                        ProgressView("Enviando copia visual…")
                    } else if let session = Auth.load(),
                              Config.hasCapability("phone.visual", in: session.scope) {
                        Button("Compartir copia visual con mis asistentes") { visualConfirm = true }
                            .disabled(preview == nil || analysis != nil)
                            .confirmationDialog("¿Guardar esta imagen en INFINITO?", isPresented: $visualConfirm,
                                                titleVisibility: .visible) {
                                Button("Enviar copia JPEG") { sendVisual(session.clientID) }
                                Button("Cancelar", role: .cancel) {}
                            } message: {
                                Text("Se guardará una copia reducida, sin EXIF ni GPS incrustados, en tu memoria cifrada. "
                                     + "Tus asistentes con permiso de lectura podrán verla. No se envía el original.")
                            }
                    } else {
                        Text("Vuelve a iniciar sesión para autorizar el permiso de copias visuales.")
                    }
                    if let visualResult { Text(visualResult).font(.callout) }
                } header: {
                    Text("Visual Memory")
                } footer: {
                    Text("Solo esta imagen. Para borrar la copia, olvida su recuerdo visual en INFINITO.")
                }
                PhotoTransferSection(items: [item], reader: reader, single: true,
                                     text: includeText ? PhotoSharing.clean(text, limit: 1000) : "",
                                     labels: includeLabels ? PhotoSharing.clean(labels, limit: 220) : "",
                                     message: $sendNotice)
                    .disabled(analysis != nil || visualSending != nil)
            } else {
                Text("Solo se envían fichas con fecha válida desde 1900 y dimensiones conocidas.")
            }
        }
        .navigationTitle(item.title)
        .task(id: phase) {
            guard phase == .active else { return }
            do {
                let bytes = try await reader.preview(item)
                try Task.checkCancellation()
                if let bytes { preview = UIImage(data: bytes) }
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
        }
        .onDisappear { clear() }
        .onChange(of: phase) { _, next in if next != .active { clear() } }
    }

    private func clear() {
        visualSending?.cancel()
        visualConfirm = false
        visualResult = nil
        analysis?.cancel()
        analysis = nil
        preview = nil
        error = nil
        text = ""
        labels = ""
        analyzed = false
        includeText = false
        includeLabels = false
    }

    private func sendVisual(_ client: String) {
        guard visualSending == nil, phase == .active, PhotoHistory.allowed() else { return }
        visualResult = nil
        visualSending = Task { @MainActor in
            defer { visualSending = nil }
            do {
                let event = try await reader.visualEvent(item, client: client)
                try Task.checkCancellation()
                guard phase == .active, PhotoHistory.allowed(), Auth.load()?.clientID == client else {
                    throw PhotoIssue.session
                }
                switch await Sender.shared.sendConfirmedObservation(event, clientID: client) {
                case .saved: visualResult = "Copia visual confirmada por INFINITO."
                case .waiting: visualResult = "Sin confirmación. Puedes volver a intentarlo sin duplicar la misma versión."
                case .signedOut: visualResult = PhotoIssue.session.localizedDescription
                case .refused(let why): visualResult = why
                }
            } catch {
                if !Task.isCancelled { visualResult = error.localizedDescription }
            }
        }
    }

    private func analyze() {
        includeText = false
        includeLabels = false
        analyzed = false
        error = nil
        analysis = Task { @MainActor in
            do {
                let result = try await reader.analyze(item)
                try Task.checkCancellation()
                text = result.text
                labels = result.labels.joined(separator: ", ")
                analyzed = true
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
            if !Task.isCancelled { analysis = nil }
        }
    }
}

private struct PhotoTransferSection: View {
    let items: [PhotoEntry]
    let reader: PhotoHistory
    var single = false
    var text = ""
    var labels = ""
    /// Kept by the screen that shows this section, so that it outlives the section (PhotoHistoryView).
    @Binding var message: String?
    @Environment(\.scenePhase) private var phase
    @State private var location = false
    @State private var confirm = false
    @State private var sending: Task<Void, Never>?
    @State private var progress = PhotoProgress()

    private var client: String? {
        guard let session = Auth.load(), Config.hasCapability("phone.photos", in: session.scope) else { return nil }
        return session.clientID
    }

    var body: some View {
        Section {
            if sending != nil {
                ProgressView(value: Double(progress.processed), total: Double(max(1, items.count)))
                Text(progress.description)
                Button("Detener después del envío en curso", role: .cancel) { sending?.cancel() }
            } else if let client {
                if !single || items.first?.gps != nil {
                    Toggle("Incluir coordenadas disponibles", isOn: $location)
                }
                if !labels.isEmpty { Text("Etiquetas a enviar: \(labels)") }
                if !text.isEmpty { Text("Texto a enviar: \(text)") }
                Button(single ? "Guardar ficha en INFINITO" : "Sincronizar metadatos pendientes") {
                    confirm = true
                }
                .confirmationDialog("¿Enviar a tu memoria personal?", isPresented: $confirm, titleVisibility: .visible) {
                    Button("Enviar datos") { start(client) }
                    Button("Cancelar", role: .cancel) {}
                } message: {
                    Text("Se revisarán \(items.count) imágenes. Se envían fecha, tamaño, tipo y referencia"
                         + (location ? ", con GPS disponible" : ", sin GPS")
                         + (text.isEmpty ? "" : ", con el texto revisado")
                         + (labels.isEmpty ? "" : ", con etiquetas") + ". No se envían imágenes.")
                }
            } else {
                Text("Para enviar datos, termina los envíos pendientes y vuelve a entrar con el permiso de Fotos. "
                     + "Cerrar sesión elimina los envíos pendientes del dispositivo.")
            }
            if let message { Text(message).font(.callout) }
        } header: {
            Text("Memoria de INFINITO")
        } footer: {
            Text("Cada versión confirmada queda como recuerdo. Quitar el permiso o borrar la foto no borra lo enviado. "
                 + "Para eliminarlo, olvida el recuerdo en INFINITO. Mientras se envía, la pantalla no se bloquea; "
                 + "si sales de la app o de esta pantalla, el envío se detiene.")
        }
        .onDisappear { interrupt() }
        .onChange(of: phase) { _, next in
            if next != .active { interrupt(); confirm = false; location = false }
        }
    }

    /// The app or this screen is no longer in front: the sending stops, and says so before anything else can.
    private func interrupt() {
        guard let sending else { return }
        message = PhotoSendNotice.interrupted
        sending.cancel()
    }

    private func start(_ client: String) {
        let selection = items
        let share = PhotoSharing(location: location, text: text, labels: labels)
        let history = reader
        let awake = ScreenAwake.shared
        message = nil
        progress = PhotoProgress()
        awake.hold()
        sending = Task { @MainActor in
            defer { sending = nil; awake.release() }
            do {
                let result = try await PhotoSync.shared.send(selection, client: client, share: share,
                    validate: { try await history.validate($0) },
                    current: { Auth.load()?.clientID == client && PhotoHistory.allowed() },
                    deliver: { await Sender.shared.sendConfirmedObservation($0, clientID: $1) },
                    progress: { state in await MainActor.run { progress = state } })
                message = result.description
            } catch {
                // A cancelled request can come back as «no confirmation from the server»: what stopped it was the
                // cancelling, and interrupt() or the stop button already chose the words.
                message = PhotoSendNotice.after(error, cancelled: Task.isCancelled, said: message)
            }
        }
    }
}
