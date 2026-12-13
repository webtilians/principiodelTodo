import SwiftUI

/// HEALTH-8, H8-2: every type of Apple Health the person lets the app read, and each of its samples. Read on this
/// iPhone only; nothing is kept or sent. Since H8-4 it is the one way into Apple Health on the app's screen, with the
/// seven-day wellbeing summary (HealthReadout) inside it; once the sending is on it reads without asking again.
struct HealthExplorerView: View {
    @StateObject private var explorer = HealthExplorer()
    @Environment(\.scenePhase) private var phase

    var body: some View {
        List {
            Section {
                NavigationLink("Resumen de bienestar de los últimos 7 días") { HealthReadout() }
                    .disabled(!explorer.available)
            }

            Section {
                Text("Cada muestra de cada tipo de dato de Apple Salud que permitas leer: valor, hora, fuente, " +
                     "dispositivo y si se introdujo a mano. Se lee en este iPhone; esta pantalla no envía ni guarda.")
                if !explorer.available {
                    Text("Apple Salud no está disponible en este dispositivo.").foregroundStyle(.secondary)
                }
                Button(explorer.rows.isEmpty ? "Explorar" : "Volver a explorar") {
                    Task { await explorer.scan() }
                }
                .disabled(explorer.busy || !explorer.available || phase != .active)
                if explorer.busy {
                    if explorer.rows.isEmpty {
                        ProgressView("Esperando el permiso de Salud…")
                    } else {
                        ProgressView("Buscando muestras: \(explorer.looked) de \(explorer.rows.count) tipos",
                                     value: Double(explorer.looked), total: Double(max(1, explorer.rows.count)))
                    }
                }
            } footer: {
                Text("iOS pide permiso una vez para todos los tipos; puedes desmarcar los que quieras. Solo lectura. " +
                     "Los permisos se cambian en Salud → Perfil → Apps → INFINITO.")
            }

            if let status = explorer.status {
                Section { Text(status).font(.callout).foregroundStyle(.secondary) }
            }

            ForEach(explorer.groups) { entry in
                Section(entry.group.title) {
                    ForEach(entry.rows) { row in
                        NavigationLink {
                            HealthTypeView(info: row.info, reader: explorer.reader)
                        } label: {
                            HealthTypeLabel(row: row)
                        }
                    }
                }
            }

            if !explorer.failed.isEmpty {
                Section("No se pudieron consultar") {
                    ForEach(explorer.failed) { row in Text(row.info.title).foregroundStyle(.secondary) }
                }
            }

            if !explorer.withoutSamples.isEmpty && !explorer.busy {
                Section {
                    DisclosureGroup("Sin muestras visibles (\(explorer.withoutSamples.count))") {
                        ForEach(explorer.withoutSamples) { row in
                            Text(row.info.title).foregroundStyle(.secondary)
                        }
                    }
                } footer: {
                    Text("Sin muestras visibles no es un cero: puede que ninguna fuente escriba ese dato o que " +
                         "no hayas permitido leerlo.")
                }
            }
        }
        .navigationTitle("Mis datos de Salud")
        .task {
            // Already allowed when the sending is on: iOS asks nothing again, so it reads straight away.
            if HealthSync.shared.enabled, explorer.rows.isEmpty, !explorer.busy, phase == .active {
                await explorer.scan()
            }
        }
        .onChange(of: phase) { _, now in
            if now == .background { explorer.clear() }
        }
    }
}

private struct HealthTypeLabel: View {
    let row: HealthTypeRow

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(row.info.title)
            if let date = row.newest {
                Text("Última: " + date.formatted(date: .abbreviated, time: .shortened))
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

/// One type: its oldest and newest sample, how many it has, and every sample of a day, a day at a time.
struct HealthTypeView: View {
    @StateObject private var model: HealthTypeExplorer
    @Environment(\.scenePhase) private var phase

    init(info: HealthTypeInfo, reader: any HealthExploring) {
        _model = StateObject(wrappedValue: HealthTypeExplorer(info: info, reader: reader))
    }

    var body: some View {
        List {
            Section {
                LabeledContent("Cómo se lee", value: model.info.kind.title)
                if !model.info.shownUnit.isEmpty { LabeledContent("Unidad", value: model.info.shownUnit) }
                if let oldest = model.oldest {
                    LabeledContent("Primera muestra", value: oldest.formatted(date: .abbreviated, time: .shortened))
                }
                if let newest = model.newest {
                    LabeledContent("Última muestra", value: newest.formatted(date: .abbreviated, time: .shortened))
                }
                if let counted = model.counted {
                    LabeledContent("Muestras en total", value: counted.formatted())
                } else if let counting = model.counting {
                    LabeledContent("Contando…", value: counting.formatted())
                } else if model.newest != nil {
                    Button(model.countFailed ? "No se pudieron contar. Reintentar" : "Contar todas las muestras") {
                        model.countAll()
                    }
                }
            }

            Section {
                if let day = model.day {
                    HStack {
                        Button { Task { await model.older() } } label: {
                            Label("Día anterior con muestras", systemImage: "chevron.left").labelStyle(.iconOnly)
                        }
                        .buttonStyle(.borderless)
                        .disabled(model.busy || model.previousDay == nil)
                        Spacer()
                        DatePicker("Día", selection: Binding(get: { day }, set: { picked in
                            Task { await model.open(picked) }
                        }), in: dateRange, displayedComponents: .date)
                        .labelsHidden()
                        .disabled(model.busy)
                        Spacer()
                        Button { Task { await model.newer() } } label: {
                            Label("Día siguiente con muestras", systemImage: "chevron.right").labelStyle(.iconOnly)
                        }
                        .buttonStyle(.borderless)
                        .disabled(model.busy || model.nextDay == nil)
                    }
                }
                if model.busy || !model.started {
                    ProgressView()
                } else if model.failed {
                    Text("No se pudo consultar.").foregroundStyle(.secondary)
                } else if model.day == nil {
                    Text("Sin muestras visibles.").foregroundStyle(.secondary)
                } else if model.samples.isEmpty {
                    Text("Sin muestras visibles este día.").foregroundStyle(.secondary)
                } else {
                    Text("\(model.samples.count.formatted()) muestras este día").font(.callout)
                    ForEach(model.visible) { row in
                        HealthSampleLine(info: model.info, row: row, day: model.day, calendar: model.calendar)
                    }
                    if model.remaining > 0 {
                        Button("Mostrar \(min(HealthTypeExplorer.pageSize, model.remaining)) más " +
                               "(quedan \(model.remaining.formatted()))") { model.showMore() }
                    }
                    if model.truncated {
                        Text("Este día tiene más de \(HealthTypeExplorer.dayLimit.formatted()) muestras: se " +
                             "muestran las primeras.").font(.caption).foregroundStyle(.secondary)
                    }
                }
            } header: {
                Text("Muestras del día")
            } footer: {
                Text("Cada muestra tal como la guardó su fuente, con las que empiezan el día anterior y lo cruzan. " +
                     "Las fuentes se solapan (el reloj y el iPhone cuentan los mismos pasos): no sumes sus valores. " +
                     "Las flechas saltan al día anterior o siguiente con muestras.")
            }
        }
        .navigationTitle(model.info.title)
        .navigationBarTitleDisplayMode(.inline)
        .task { if !model.started { await model.start() } }
        .onChange(of: phase) { _, now in
            if now == .background { model.clear() }
            if now == .active && !model.started { Task { await model.start() } }
        }
        .onDisappear { model.clear() }
    }

    private var dateRange: ClosedRange<Date> {
        let low = model.oldest ?? model.day ?? Date()
        let high = max(model.newest ?? model.day ?? Date(), low)
        return model.calendar.startOfDay(for: low)...high
    }
}

private struct HealthSampleLine: View {
    let info: HealthTypeInfo
    let row: HealthSampleRow
    let day: Date?
    let calendar: Calendar

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(info.describe(row)).font(.body.monospacedDigit())
            Text(interval).font(.caption.monospacedDigit())
            Text(origin).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func moment(_ date: Date) -> String {
        if let day, calendar.isDate(date, inSameDayAs: day) {
            return date.formatted(date: .omitted, time: .standard)
        }
        return date.formatted(date: .abbreviated, time: .standard)
    }

    private var interval: String {
        row.start == row.end ? moment(row.start) : "\(moment(row.start)) – \(moment(row.end))"
    }

    private var origin: String {
        var parts = [row.source.name]
        if let device = row.device { parts.append(device) }
        if row.userEntered { parts.append("Introducido a mano") }
        return parts.joined(separator: " · ")
    }
}
