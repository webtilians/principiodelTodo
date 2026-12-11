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
                Toggle("Comprobar fecha de última muestra por fuente", isOn: $inventory.checkSourceRecency)
                    .disabled(inventory.busy || !inventory.available)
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
                if let summary = inventory.wellbeing {
                    Section {
                        WellbeingSummaryReadout(summary: summary, selected: inventory.selection)
                    } header: {
                        Text("Resumen de bienestar")
                    } footer: {
                        Text("Solo describe los registros visibles; no mide recuperación ni estado de salud. " +
                             "Las medias excluyen hoy y los días sin datos. Pulso y HRV son medias de medias diarias, " +
                             "no de todas las muestras. El sueño usa ventanas de mediodía a mediodía; " +
                             "compartir fecha no implica coincidencia horaria ni causalidad.")
                    }
                }
                Section {
                    SourceCoverageReadout(rows: HealthCoverageRow.rows(from: inventory.rows),
                                          checkedRecency: inventory.checkSourceRecency)
                } header: {
                    Text("Cobertura de Huawei y otras fuentes")
                } footer: {
                    Text("Identificación orientativa por nombre e identificador de la fuente de Salud. " +
                         "No confirma qué reloj produjo una muestra, conexión actual ni última sincronización. " +
                         "Sin fuente visible no significa que Huawei no pueda compartir esa categoría.")
                }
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
                            if row.metric == .sleep {
                                if row.totalFailed {
                                    Text("No se pudo consultar el sueño.").foregroundStyle(.secondary)
                                } else {
                                    SleepHistoryReadout(nights: row.sleep)
                                }
                            }
                            if row.metric == .workouts {
                                if row.totalFailed {
                                    Text("No se pudieron consultar los entrenamientos.").foregroundStyle(.secondary)
                                } else {
                                    WorkoutHistoryReadout(entries: row.workouts)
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


private struct SleepHistoryReadout: View {
    let nights: [SleepNightResult]

    private func duration(_ seconds: TimeInterval) -> String {
        let minutes = Int(seconds / 60)
        return "\(minutes / 60) h \(minutes % 60) min"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach(nights) { entry in
                VStack(alignment: .leading, spacing: 3) {
                    Text(entry.night.day.label + (entry.night.partial ? " (parcial)" : ""))
                        .font(.subheadline)
                    if let s = entry.summary {
                        Text(s.asleep > 0 ? "Sueño registrado: \(duration(s.asleep))" : "Sin sueño registrado")
                            .font(.callout)
                        if s.inBed > 0 { Text("En cama: \(duration(s.inBed))") }
                        if s.awake > 0 { Text("Despierto registrado: \(duration(s.awake))") }
                        if s.core > 0 { Text("Ligero/intermedio: \(duration(s.core))") }
                        if s.deep > 0 { Text("Profundo: \(duration(s.deep))") }
                        if s.rem > 0 { Text("REM: \(duration(s.rem))") }
                        if s.unspecified > 0 { Text("Sin fase: \(duration(s.unspecified))") }
                        if s.stageConflict > 0 { Text("Fases discrepantes: \(duration(s.stageConflict))") }
                        if s.stateConflict > 0 {
                            Text("Sueño/despierto discrepante: \(duration(s.stateConflict)) (excluido del sueño)")
                        }
                    } else {
                        Text("Sin datos visibles").foregroundStyle(.secondary)
                    }
                }
                .font(.caption)
            }
            Text("Cada fecha agrupa desde las 12:00 del día anterior hasta las 12:00 de esa fecha (o hasta la consulta). " +
                 "Puede incluir siestas. Las fases son estimaciones registradas. En cama no equivale a dormido; " +
                 "los huecos no se interpretan como vigilia.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .privacySensitive()
    }
}


private struct WorkoutHistoryReadout: View {
    let entries: [WorkoutEntry]

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if entries.isEmpty {
                Text("Sin entrenamientos visibles en este período.").foregroundStyle(.secondary)
            }
            ForEach(entries) { entry in
                VStack(alignment: .leading, spacing: 4) {
                    Text(entry.record.activityTitle).font(.subheadline)
                    Text("\(entry.startLabel) – \(entry.endLabel)")
                    if let seconds = entry.record.duration {
                        Text("Duración registrada: \((seconds / 60).formatted(.number.precision(.fractionLength(0...1)))) min")
                    } else {
                        Text("Duración no disponible")
                    }
                    if let km = entry.record.kilometers {
                        Text("Distancia: \(km.formatted(.number.precision(.fractionLength(0...2)))) km")
                    } else {
                        Text("Distancia no disponible")
                    }
                    if let kcal = entry.record.activeKilocalories {
                        Text("Energía registrada: \(kcal.formatted(.number.precision(.fractionLength(0)))) kcal")
                    } else {
                        Text("Energía no disponible")
                    }
                    Text(entry.record.source.label).foregroundStyle(.secondary)
                    if entry.overlapsAnother {
                        Text("Se solapa con otro registro; posible duplicado o actividad simultánea.")
                            .foregroundStyle(.secondary)
                    }
                }
                .font(.caption)
            }
            Text("Sesiones terminadas en los últimos siete días civiles. " +
                 "Duración y cantidades según cada registro; no se suman sesiones solapadas. " +
                 "La energía es estimada. No se consultan rutas GPS ni otras muestras asociadas.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .privacySensitive()
    }
}


private struct SourceCoverageReadout: View {
    let rows: [HealthCoverageRow]
    let checkedRecency: Bool

    private func status(_ state: HealthCoverageState) -> String {
        switch state {
        case .notSelected: return "No consultado"
        case .sourceError: return "Error de consulta de fuentes"
        case .noVisibleSources: return "Sin fuentes visibles"
        case .otherSourcesOnly: return "Otras fuentes visibles"
        case .huaweiCandidate: return "Posible fuente Huawei"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach(rows) { row in
                VStack(alignment: .leading, spacing: 4) {
                    Text(row.metric.title).font(.subheadline)
                    Text(status(row.state)).foregroundStyle(.secondary)
                    ForEach(row.candidates, id: \.self) { source in
                        Text(source.label)
                    }
                    if checkedRecency {
                        ForEach(row.details) { detail in
                            VStack(alignment: .leading, spacing: 2) {
                                Text(detail.source.label)
                                if detail.failed {
                                    Text("No se pudo consultar la fecha.").foregroundStyle(.secondary)
                                } else if let end = detail.latestEnd {
                                    Text("Última muestra finalizada: \(end.formatted(date: .abbreviated, time: .shortened))")
                                } else {
                                    Text("Sin fecha visible").foregroundStyle(.secondary)
                                }
                            }
                        }
                        if row.detailsLimited {
                            Text("Fechas limitadas a ocho fuentes por categoría; inventario completo debajo.")
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .font(.caption)
            }
            Text("Para comprobar el reloj, revisa en Apple Salud los permisos de Huawei Salud y de INFINITO, " +
                 "sincroniza primero el reloj en su app y vuelve a consultar. Las fechas son de las muestras, " +
                 "no de su transferencia al iPhone.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .privacySensitive()
    }
}


private struct WellbeingSummaryReadout: View {
    let summary: WellbeingSummary
    let selected: Set<HealthMetric>

    private func label(_ value: WellbeingValue, metric: HealthMetric) -> String {
        switch value {
        case .notSelected: return "No consultado"
        case .failed: return "Error de consulta"
        case .unavailable: return "Sin datos visibles"
        case .recorded(let number): return WellbeingSummary.display(number, metric: metric)
        case .workoutRecords(let count, let overlapping):
            return overlapping > 0 ? "\(count) registros (\(overlapping) solapados)" : "\(count) registros"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Medias de los seis días anteriores").font(.subheadline)
            ForEach(summary.averages) { item in
                VStack(alignment: .leading, spacing: 3) {
                    LabeledContent(item.metric.title,
                        value: item.average.map { WellbeingSummary.display($0, metric: item.metric) } ?? "Sin media")
                    Text("\(item.observedDays) de \(item.expectedDays) días con registros utilizables")
                        .foregroundStyle(.secondary)
                }
                .font(.caption)
            }
            Text("Vista por fecha").font(.subheadline)
            ForEach(summary.days.reversed()) { entry in
                DisclosureGroup {
                    ForEach(HealthMetric.allCases.filter { selected.contains($0) }) { metric in
                        LabeledContent(metric.title,
                            value: label(entry.values[metric] ?? .notSelected, metric: metric))
                            .font(.caption)
                    }
                    if entry.sleepStateConflict {
                        Text("Sueño excluido del resumen por mediciones contradictorias. Consulta el detalle.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                } label: {
                    Text(entry.day.label + (entry.day.partial ? " (hoy, parcial)" : ""))
                        .font(.subheadline)
                }
            }
            Text("Los entrenamientos se cuentan como registros, no como actividades únicas. " +
                 "No se suman distancias ni calorías de distintas categorías.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .privacySensitive()
    }
}
