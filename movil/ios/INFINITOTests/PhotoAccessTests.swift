import Photos
import XCTest
@testable import INFINITO

@MainActor
private final class FakePhotoLibrary: PhotoLibraryReading {
    var status: PHAuthorizationStatus = .notDetermined
    var decision: PHAuthorizationStatus = .limited
    var total = 3
    var requests = 0
    var fetches = 0
    var onRequest: (() -> Void)?
    var onFetch: (() -> Void)?

    func request() async {
        requests += 1
        status = decision
        onRequest?()
    }

    func imageCount() async -> Int {
        fetches += 1
        onFetch?()
        return total
    }
}

final class PhotoAccessTests: XCTestCase {
    @MainActor
    func testOpeningDoesNotPromptOrFetchWithoutPermission() async {
        let library = FakePhotoLibrary()
        let access = PhotoAccess(library: library)
        await access.refresh()
        XCTAssertEqual(library.requests, 0)
        XCTAssertEqual(library.fetches, 0)
        XCTAssertNil(access.count)
        XCTAssertFalse(access.busy)
    }

    @MainActor
    func testLimitedSelectionCanShrinkToZeroWithoutAnotherPrompt() async {
        let library = FakePhotoLibrary()
        let access = PhotoAccess(library: library)
        await access.refresh(requestIfNeeded: true)
        XCTAssertEqual(access.status, .limited)
        XCTAssertEqual(access.count, 3)
        library.total = 0
        await access.refresh()
        XCTAssertEqual(access.count, 0)
        XCTAssertEqual(library.requests, 1)
        XCTAssertEqual(library.fetches, 2)
    }

    @MainActor
    func testDenialAndRestrictionsNeverReadOrReprompt() async {
        let library = FakePhotoLibrary()
        library.decision = .denied
        let access = PhotoAccess(library: library)
        await access.refresh(requestIfNeeded: true)
        XCTAssertEqual(access.status, .denied)
        await access.refresh(requestIfNeeded: true)
        library.status = .restricted
        await access.refresh(requestIfNeeded: true)
        XCTAssertEqual(access.status, .restricted)
        XCTAssertEqual(library.requests, 1)
        XCTAssertEqual(library.fetches, 0)
        XCTAssertNil(access.count)
    }

    @MainActor
    func testRevocationClearsFullCount() async {
        let library = FakePhotoLibrary()
        library.status = .authorized
        let access = PhotoAccess(library: library)
        await access.refresh()
        XCTAssertEqual(access.count, 3)
        library.status = .denied
        await access.refresh()
        XCTAssertNil(access.count)
        XCTAssertEqual(library.fetches, 1)
        XCTAssertEqual(library.requests, 0)
    }

    @MainActor
    func testNarrowerPermissionDuringFetchDiscardsFullCount() async {
        let library = FakePhotoLibrary()
        library.status = .authorized
        let access = PhotoAccess(library: library)
        library.onFetch = { [weak library] in library?.status = .limited }
        await access.refresh()
        XCTAssertEqual(access.status, .limited)
        XCTAssertNil(access.count)
        XCTAssertFalse(access.busy)
    }

    @MainActor
    func testLeavingDuringPromptDoesNotStartFetch() async {
        let library = FakePhotoLibrary()
        let access = PhotoAccess(library: library)
        library.onRequest = { [weak access] in access?.clear() }
        await access.refresh(requestIfNeeded: true)
        XCTAssertEqual(library.fetches, 0)
        XCTAssertNil(access.count)
        XCTAssertFalse(access.busy)
    }

    @MainActor
    func testLeavingDuringFetchDiscardsLateResult() async {
        let library = FakePhotoLibrary()
        library.status = .limited
        let access = PhotoAccess(library: library)
        library.onFetch = { [weak access] in access?.clear() }
        await access.refresh()
        XCTAssertEqual(library.fetches, 1)
        XCTAssertNil(access.count)
        XCTAssertFalse(access.busy)
    }
}
