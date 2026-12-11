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
                            if let today = row.today {
                                Text("Hoy: \(today)").font(.title3)
                            } else if row.metric.todayUnit != nil {
                                Text(row.totalFailed ? "No se pudo consultar el total de hoy."
                                     : "Total de hoy no disponible.").foregroundStyle(.secondary)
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
                         "Los totales de hoy proceden de HealthKit y pueden diferir de Apple Salud. " +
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
