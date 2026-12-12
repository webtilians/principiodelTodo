import CoreLocation
import CryptoKit
import Photos
import UIKit
import Vision

/// Value snapshots only. Raw PhotoKit identifiers never leave this process.
struct PhotoEntry: Identifiable, Equatable, Sendable {
    let id: String
    let created: Date?
    let modified: Date?
    let kind: String
    let width: Int
    let height: Int
    let latitude: Double?
    let longitude: Double?

    var title: String {
        switch kind {
        case "screenshot": return "Captura"
        case "live": return "Live Photo"
        default: return "Foto"
        }
    }

    var gps: String? {
        guard let latitude, let longitude, latitude.isFinite, longitude.isFinite,
              abs(latitude) <= 90, abs(longitude) <= 180 else { return nil }
        return String(format: "%.4f, %.4f", locale: Locale(identifier: "en_US_POSIX"), latitude, longitude)
    }

    var canSend: Bool {
        guard let created, created >= Date(timeIntervalSince1970: -2208988800), created <= Date() else { return false }
        return (1...200_000).contains(width) && (1...200_000).contains(height)
    }

    static func digest(_ value: String) -> String {
        SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    func payload(client: String, share: PhotoSharing) -> [String: JSONValue] {
        let ref = String(Self.digest(client + ":" + id).prefix(16))
        var result: [String: JSONValue] = ["ref": .string(ref), "width": .int(width),
                                           "height": .int(height), "kind": .string(kind)]
        if share.location, gps != nil, let latitude, let longitude {
            result["lat"] = .double((latitude * 10000).rounded() / 10000)
            result["lon"] = .double((longitude * 10000).rounded() / 10000)
        }
        if !share.text.isEmpty { result["ocr"] = .string(share.text) }
        if !share.labels.isEmpty { result["labels"] = .string(share.labels) }
        return result
    }

    func fingerprint(client: String, share: PhotoSharing) throws -> String {
        guard canSend, let created else { throw PhotoIssue.changed }
        let fields = payload(client: client, share: share)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let canonical = try encoder.encode(fields).base64EncodedString()
        // Stable across retries, time-zone changes and app restarts.
        return Self.digest("phone.photos|\(created.timeIntervalSince1970)|\(canonical)")
    }

    func visualEvent(client: String, jpeg: Data) throws -> DeviceEvent {
        guard canSend, let created, !jpeg.isEmpty, jpeg.count <= 128 * 1024 else { throw PhotoIssue.refused }
        var fields = payload(client: client, share: PhotoSharing())
        fields["jpeg"] = .string(jpeg.base64EncodedString())
        var event = DeviceEvent(capability: "phone.visual", type: "completed", from: created, to: created,
                                payload: fields)
        event.event_id = Self.digest("phone.visual|1|" + (try fingerprint(client: client, share: PhotoSharing()))
            + "|" + String(modified?.timeIntervalSince1970 ?? 0))
        return event
    }

    func event(client: String, share: PhotoSharing) throws -> DeviceEvent {
        guard let created else { throw PhotoIssue.changed }
        var event = DeviceEvent(capability: "phone.photos", type: "completed", from: created, to: created,
                                payload: payload(client: client, share: share))
        event.event_id = try fingerprint(client: client, share: share)
        return event
    }
}

struct PhotoSharing: Sendable {
    var location = false
    var text = ""
    var labels = ""

    static func clean(_ input: String, limit: Int) -> String {
        let flat = input.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        return String(flat.unicodeScalars.prefix(limit))
    }
}

enum PhotoIssue: LocalizedError {
    case changed, unavailable, analysis, offline, refused, session, storage

    var errorDescription: String? {
        switch self {
        case .changed: return "La foto o su permiso ha cambiado. Vuelve a abrir el historial."
        case .unavailable: return "No hay copia local utilizable. Abre la foto en Fotos para descargarla y vuelve a intentarlo."
        case .analysis: return "No se pudo analizar la imagen en el iPhone."
        case .offline: return "Sin confirmación del servidor. Espera y vuelve a sincronizar para reanudar."
        case .refused: return "Envío rechazado. Comprueba el permiso de Fotos en Apps y revisa los datos antes de reintentar."
        case .session: return "Vuelve a entrar en INFINITO para autorizar el envío de datos de Fotos."
        case .storage: return "No se pudo guardar el progreso en el iPhone. Puedes volver a intentarlo."
        }
    }
}

struct PhotoReading: Sendable {
    let text: String
    let labels: [String]
}

/// All synchronous PhotoKit and Vision work runs on a separate actor, including iCloud availability checks.
actor PhotoHistory {
    static func allowed() -> Bool {
        let status = PHPhotoLibrary.authorizationStatus(for: .readWrite)
        return status == .limited || status == .authorized
    }

    private func entry(_ asset: PHAsset) -> PhotoEntry {
        let point = asset.location?.coordinate
        let type = asset.mediaSubtypes.contains(.photoScreenshot) ? "screenshot" :
            (asset.mediaSubtypes.contains(.photoLive) ? "live" : "photo")
        return PhotoEntry(id: asset.localIdentifier, created: asset.creationDate, modified: asset.modificationDate,
                          kind: type, width: asset.pixelWidth, height: asset.pixelHeight,
                          latitude: point?.latitude, longitude: point?.longitude)
    }

    func scan(from: Date? = nil, to: Date? = nil) throws -> [PhotoEntry] {
        guard Self.allowed() else { throw PhotoIssue.changed }
        let options = PHFetchOptions()
        options.includeHiddenAssets = false
        if let from, let to {
            options.predicate = NSPredicate(format: "creationDate >= %@ AND creationDate < %@", from as NSDate, to as NSDate)
        }
        options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
        let assets = PHAsset.fetchAssets(with: .image, options: options)
        var list: [PhotoEntry] = []
        list.reserveCapacity(assets.count)
        for index in 0..<assets.count {
            try Task.checkCancellation()
            autoreleasepool {
                let asset = assets.object(at: index)
                if !asset.isHidden { list.append(entry(asset)) }
            }
        }
        guard Self.allowed() else { throw PhotoIssue.changed }
        return list
    }

    private func asset(_ item: PhotoEntry) throws -> PHAsset {
        try Task.checkCancellation()
        guard Self.allowed(),
              let asset = PHAsset.fetchAssets(withLocalIdentifiers: [item.id], options: nil).firstObject,
              asset.mediaType == .image, !asset.isHidden, entry(asset) == item else { throw PhotoIssue.changed }
        return asset
    }

    func validate(_ item: PhotoEntry) throws { _ = try asset(item) }

    private func image(_ item: PhotoEntry, size: CGFloat) throws -> UIImage {
        let current = try asset(item)
        let options = PHImageRequestOptions()
        options.isNetworkAccessAllowed = false
        options.isSynchronous = true
        options.deliveryMode = .highQualityFormat
        options.resizeMode = .fast
        var output: UIImage?
        PHImageManager.default().requestImage(for: current, targetSize: CGSize(width: size, height: size),
                                              contentMode: .aspectFit, options: options) { image, _ in
            output = image
        }
        guard let output else { throw PhotoIssue.unavailable }
        try validate(item)
        return output
    }

    func preview(_ item: PhotoEntry) throws -> Data? {
        try image(item, size: 640).jpegData(compressionQuality: 0.8)
    }

    /// One explicitly selected visual copy, never the original or a raw PhotoKit identifier.
    /// No EXIF or GPS is carried in the rendered JPEG. No bytes are written to the outbox.
    func visualEvent(_ item: PhotoEntry, client: String) throws -> DeviceEvent {
        guard item.canSend else { throw PhotoIssue.changed }
        let picture = try image(item, size: 1024)
        let ratio = min(1, 1024 / max(picture.size.width, picture.size.height))
        let size = CGSize(width: max(1, floor(picture.size.width * ratio)),
                          height: max(1, floor(picture.size.height * ratio)))
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let upright = UIGraphicsImageRenderer(size: size, format: format).image { context in
            UIColor.black.setFill()
            context.fill(CGRect(origin: .zero, size: size))
            picture.draw(in: CGRect(origin: .zero, size: size))
        }
        let qualities: [CGFloat] = [0.8, 0.65, 0.5, 0.35, 0.2]
        guard let bytes = qualities.lazy.compactMap({ upright.jpegData(compressionQuality: $0) })
            .first(where: { $0.count <= 128 * 1024 }) else { throw PhotoIssue.analysis }
        try validate(item)
        return try item.visualEvent(client: client, jpeg: bytes)
    }

    func analyze(_ item: PhotoEntry) throws -> PhotoReading {
        let picture = try image(item, size: 1800)
        // Normalise rotations and mirrored images before Vision. Never write a file.
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let renderer = UIGraphicsImageRenderer(size: picture.size, format: format)
        let upright = renderer.image { _ in picture.draw(at: .zero) }
        guard let pixels = upright.cgImage else { throw PhotoIssue.analysis }
        try Task.checkCancellation()
        let ocr = VNRecognizeTextRequest()
        ocr.recognitionLevel = .accurate
        ocr.recognitionLanguages = ["es-ES", "en-US"]
        let objects = VNClassifyImageRequest()
        do { try VNImageRequestHandler(cgImage: pixels, options: [:]).perform([ocr, objects]) }
        catch { throw PhotoIssue.analysis }
        try validate(item)
        let lines = (ocr.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        let labels = (objects.results ?? []).filter { $0.confidence >= 0.5 }.prefix(5).map { $0.identifier }
        return PhotoReading(text: lines.joined(separator: "\n"), labels: labels)
    }
}
