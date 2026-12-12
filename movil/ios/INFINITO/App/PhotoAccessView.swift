import SwiftUI
import Photos
import PhotosUI

/// The presenter belongs to this navigation destination, even with multiple scenes.
private struct PhotoPickerAnchor: UIViewControllerRepresentable {
    let controller: UIViewController

    func makeUIViewController(context: Context) -> UIViewController { controller }
    func updateUIViewController(_ uiViewController: UIViewController, context: Context) {}
}

struct PhotoAccessView: View {
    @Environment(\.scenePhase) private var phase
    @Environment(\.openURL) private var openURL
    @StateObject private var access = PhotoAccess(library: SystemPhotoLibrary())
    @State private var presenter = UIViewController()
    @State private var revision = 0
    @State private var onDemand = OnDemandPhotos.enabled()

    var body: some View {
        List {
            Section {
                LabeledContent("Permiso", value: permissionText)
                switch access.status {
                case .notDetermined:
                    Button("Solicitar acceso a Fotos") {
                        Task { await access.refresh(requestIfNeeded: true) }
                    }
                case .authorized, .limited:
                    if let count = access.count, phase == .active {
                        LabeledContent("Fotos visibles", value: count.formatted())
                        if count == 0 {
                            Text("No hay fotos visibles con el permiso actual.")
                                .foregroundStyle(.secondary)
                        }
                    }
                    if access.status == .limited {
                        Button("Cambiar selección de fotos") {
                            guard presenter.viewIfLoaded?.window != nil,
                                  PHPhotoLibrary.authorizationStatus(for: .readWrite) == .limited else {
                                revision += 1
                                return
                            }
                            PHPhotoLibrary.shared().presentLimitedLibraryPicker(from: presenter) { _ in
                                // The callback contains additions only. Recount even after removals.
                                Task { @MainActor in revision += 1 }
                            }
                        }
                    }
                    Button("Actualizar recuento") { revision += 1 }
                    NavigationLink("Explorar historial de fotos") { PhotoHistoryView() }
                case .denied:
                    Text("Puedes permitir el acceso a Fotos desde los ajustes de INFINITO.")
                case .restricted:
                    Text("Una restricción del dispositivo impide acceder a Fotos.")
                @unknown default:
                    Text("No se pudo determinar el permiso de Fotos.")
                }
                if access.busy { ProgressView("Consultando Fotos…") }
                if access.status == .limited || access.status == .authorized || access.status == .denied {
                    Button("Abrir Ajustes") {
                        if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                    }
                }
            } header: {
                Text("Acceso a la fototeca")
            } footer: {
                Text("Puedes elegir solo algunas fotos. El historial excluye vídeos y fotos ocultas. "
                     + "Las copias visuales solo se envían al confirmar o al activar el acceso bajo demanda.")
            }
            .disabled(access.busy)
            Section {
                if !(Auth.load().map { Config.hasCapability("phone.visual.request", in: $0.scope) } ?? false) {
                    Text("Vuelve a entrar en INFINITO para autorizar fotos bajo demanda.").font(.caption)
                }
                Toggle("Fotos bajo demanda", isOn: $onDemand)
                    .disabled(!PhotoHistory.allowed() || !(Auth.load().map { Config.hasCapability("phone.visual.request", in: $0.scope) } ?? false))
                    .onChange(of: onDemand) { _, enabled in
                        OnDemandPhotos.setEnabled(enabled)
                        if enabled {
                            UIApplication.shared.registerForRemoteNotifications()
                            Task { await OnDemandPhotos.shared.registerPush(); _ = await OnDemandPhotos.shared.run() }
                        } else {
                            Task { await OnDemandPhotos.shared.disable() }
                        }
                    }
            } header: {
                Text("Acceso de mis asistentes")
            } footer: {
                Text("Si lo activas, tus asistentes con permiso completo pueden solicitar las fotos visibles de un día sin otra confirmación. Se envían copias JPEG temporales, no los originales. Puedes desactivarlo aquí en cualquier momento. iOS puede retrasar la recepción; abre INFINITO si sucede.")
            }
        }
        .navigationTitle("Fotos")
        .background { PhotoPickerAnchor(controller: presenter).allowsHitTesting(false) }
        .task(id: revision) {
            if phase == .active { await access.refresh(); onDemand = OnDemandPhotos.enabled() }
        }
        .onChange(of: phase) { _, next in
            if next == .active { revision += 1 } else { access.clear() }
        }
        .onDisappear { access.clear() }
    }

    private var permissionText: String {
        switch access.status {
        case .notDetermined: return "Sin solicitar"
        case .limited: return "Limitado"
        case .authorized: return "Completo"
        case .denied: return "Denegado"
        case .restricted: return "Restringido"
        @unknown default: return "Desconocido"
        }
    }
}
