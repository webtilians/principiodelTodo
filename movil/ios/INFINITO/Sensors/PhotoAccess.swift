import Photos
import SwiftUI

@MainActor
protocol PhotoLibraryReading {
    var status: PHAuthorizationStatus { get }
    func request() async
    func imageCount() async -> Int
}

struct SystemPhotoLibrary: PhotoLibraryReading {
    var status: PHAuthorizationStatus {
        PHPhotoLibrary.authorizationStatus(for: .readWrite)
    }

    func request() async {
        // PhotoKit has no separate read-only level. Never perform changes.
        _ = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
    }

    func imageCount() async -> Int {
        // Keep the fetch and all PhotoKit objects off the main actor. No image data is requested.
        await Task.detached(priority: .userInitiated) {
            let options = PHFetchOptions()
            options.includeHiddenAssets = false
            return PHAsset.fetchAssets(with: .image, options: options).count
        }.value
    }
}

@MainActor
final class PhotoAccess: ObservableObject {
    @Published private(set) var status: PHAuthorizationStatus
    @Published private(set) var count: Int?
    @Published private(set) var busy = false
    private let library: any PhotoLibraryReading
    private var generation = 0

    init(library: any PhotoLibraryReading) {
        self.library = library
        status = library.status
    }

    func clear() {
        generation += 1
        count = nil
        busy = false
    }

    func refresh(requestIfNeeded: Bool = false) async {
        guard !busy, !Task.isCancelled else { return }
        count = nil
        busy = true
        let current = generation
        defer { if current == generation { busy = false } }

        status = library.status
        if status == .notDetermined && requestIfNeeded {
            await library.request()
            guard current == generation, !Task.isCancelled else { return }
            status = library.status
        }
        let permission = status
        guard permission == .authorized || permission == .limited else { return }
        let total = await library.imageCount()
        guard current == generation, !Task.isCancelled else { return }
        status = library.status
        // A full-library result must never appear under a newly limited permission.
        if status == permission { count = total }
    }
}
