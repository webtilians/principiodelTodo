import SwiftUI

struct HealthReadout: View {
    @StateObject private var inventory = HealthInventory()
    @Environment(\.scenePhase) private var phase

    var body: some View {
        List {
            Section {
                Text("Consulta tus datos de actividad física para conocer tu bienestar. " +
                     "Todo se queda en esta pantalla; no se envía al servidor ni se conserva en la app.")
                if !inventory.available {
                    Text("Apple Salud no está disponible en este dispositivo.")
                        .foregroundStyle(.secondary)
                }
            }
            Section {
                ForEach(HealthMetric.allCases) { metric in
                    Toggle(metric.title, isOn: Binding(
                        get: { inventory.selection.contains(metric) },
                        set: { enabled in
                            var selected = inventory.selection
                            if enabled { selected.insert(metric) } else { selected.remove(metric) }
                            inventory.selection = selected
                        }))
                    .disabled(inventory.busy || !inventory.available)
                }
                Button("Autorizar y consultar") { Task { await inventory.read() } }
                    .disabled(inventory.busy || inventory.selection.isEmpty || !inventory.available || phase != .active)
                if inventory.busy { ProgressView("Consultando Salud…") }
            } header: {
                Text("Elige qué consultar")
            } footer: {
                Text("Solo lectura, sin acceso en segundo plano. Puedes gestionar los permisos en Apple Salud. " +
                     "Terminar la solicitud de permisos no demuestra que todos se hayan concedido.")
            }

            if let status = inventory.status {
                Section { Text(status).font(.callout).foregroundStyle(.secondary) }
            }

            if !inventory.rows.isEmpty {
                Section {
                    if let readAt = inventory.readAt {
                        LabeledContent("Consultado", value: readAt.formatted(date: .abbreviated, time: .shortened))
                    }
                    ForEach(inventory.rows) { row in
                        VStack(alignment: .leading, spacing: 5) {
                            Text(row.metric.title).font(.headline)
                            if row.metric.dailyUnit != nil {
                                if row.totalFailed {
                                    Text("No se pudo consultar el historial diario.").foregroundStyle(.secondary)
                                } else {
                                    ActivityHistoryReadout(metric: row.metric, days: row.history)
                                }
                            }
                            if row.metric.cardiacUnit != nil {
                                if row.totalFailed {
                                    Text("No se pudo consultar el historial cardíaco.").foregroundStyle(.secondary)
                                } else {
                                    CardiacHistoryReadout(metric: row.metric, days: row.cardiac)
                                }
                            }
                            if row.sourceFailed {
                                Text("No se pudieron consultar las fuentes.").foregroundStyle(.secondary)
                            } else if row.sources.isEmpty {
                                Text("Sin fuentes visibles para este período.").foregroundStyle(.secondary)
                            } else {
                                ForEach(row.sources, id: \.self) { source in
                                    Text(source.label).font(.caption).foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                    Button("Limpiar consulta", role: .destructive) { inventory.clear() }
                } header: {
                    Text("Datos y fuentes disponibles")
                } footer: {
                    Text("Fuentes que aportaron muestras visibles en los últimos siete días civiles. " +
                         "Los totales diarios proceden de HealthKit y pueden diferir de Apple Salud; hoy es parcial. " +
                         "La energía activa es estimada y no incluye la energía en reposo. " +
                         "Una fuente visible no acredita todos los datos de un reloj; ningún resultado " +
                         "no significa cero actividad ni confirma una denegación.")
                }
            }
        }
        .navigationTitle("Salud y actividad")
        .onDisappear { inventory.clear() }
        .onChange(of: phase) { _, now in
            if now == .background { inventory.clear() }
        }
    }
}


/// No goal or inference: a bounded chart with text for every day, including missing values.
private struct ActivityHistoryReadout: View {
    let metric: HealthMetric
    let days: [HealthDayValue]

    private var maximum: Double { days.compactMap(\.value).max() ?? 0 }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(days) { entry in
                VStack(alignment: .leading, spacing: 3) {
                    HStack {
                        Text(entry.day.partial ? "Hoy (parcial)" : entry.day.label)
                        Spacer()
                        Text(metric.display(entry.value) ?? "Sin datos")
                            .monospacedDigit()
                    }
                    .font(.caption)
                    if let value = entry.value {
                        GeometryReader { proxy in
                            ZStack(alignment: .leading) {
                                Capsule().fill(Color.secondary.opacity(0.12))
                                Capsule().fill(Color.accentColor)
                                    .frame(width: maximum > 0 ? proxy.size.width * CGFloat(value / maximum) : 0)
                            }
                        }
                        .frame(height: 7)
                        .accessibilityHidden(true)
                    }
                }
            }
        }
        .privacySensitive()
    }
}


/// No diagnostic ranges or alerts. Daily summaries only describe the visible recordings.
private struct CardiacHistoryReadout: View {
    let metric: HealthMetric
    let days: [HealthCardiacDay]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(days) { entry in
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(entry.day.partial ? "Hoy (parcial)" : entry.day.label)
                        Spacer()
                        if let stats = entry.statistics {
                            Text("Media: \(metric.display(stats.average) ?? "—")").monospacedDigit()
                        } else {
                            Text("Sin datos").foregroundStyle(.secondary)
                        }
                    }
                    if let stats = entry.statistics, let low = metric.display(stats.minimum),
                       let high = metric.display(stats.maximum) {
                        Text("Mín. \(low) · Máx. \(high)").foregroundStyle(.secondary)
                    }
                }
                .font(.caption)
            }
            Text(metric == .heartRate
                 ? "Resumen de pulsaciones registradas; no equivale a frecuencia en reposo ni a monitorización continua."
                 : "HRV: SDNN registrado en milisegundos. No equivale a RMSSD ni a una puntuación de recuperación.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .privacySensitive()
    }
}
