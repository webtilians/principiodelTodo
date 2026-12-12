import XCTest
@testable import INFINITO

final class PhotoHistoryTests: XCTestCase {
    private func photo(_ id: String = "asset-local-only", date: Date? = Date(timeIntervalSince1970: 1600000000),
                       latitude: Double? = 40.123456, longitude: Double? = -3.987654) -> PhotoEntry {
        PhotoEntry(id: id, created: date, modified: nil, kind: "photo", width: 100, height: 200,
                   latitude: latitude, longitude: longitude)
    }

    private func receipts() -> PhotoReceipts {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return PhotoReceipts(directory: dir)
    }

    func testMinimalMetadataByDefault() throws {
        let item = photo()
        let event = try item.event(client: "A", share: PhotoSharing())
        XCTAssertEqual(event.capability, "phone.photos")
        XCTAssertEqual(event.origin, "observed")
        XCTAssertEqual(event.observed_from, event.observed_to)
        XCTAssertEqual(event.observed_from, DeviceEvent.stamp(try XCTUnwrap(item.created)))
        XCTAssertEqual(Set(event.payload.keys), ["kind", "width", "height", "ref"])
        XCTAssertFalse(String(decoding: try JSONEncoder().encode(event), as: UTF8.self).contains(item.id))
        XCTAssertEqual(event.event_id.count, 64)
        XCTAssertEqual(event.event_id, try item.fingerprint(client: "A", share: PhotoSharing()))
        XCTAssertNotEqual(event.event_id, try item.fingerprint(client: "B", share: PhotoSharing()))
        XCTAssertNotEqual(event.event_id, try photo("other").fingerprint(client: "A", share: PhotoSharing()))
    }

    func testVisualCopyUsesSeparateScopeAndSameOpaqueReference() throws {
        let item = photo()
        let jpeg = Data([0xff, 0xd8, 0xff, 0xe0])
        let event = try item.visualEvent(client: "A", jpeg: jpeg)
        XCTAssertEqual(event.capability, "phone.visual")
        XCTAssertEqual(event.payload["ref"], item.payload(client: "A", share: PhotoSharing())["ref"])
        XCTAssertEqual(event.payload["jpeg"], .string(jpeg.base64EncodedString()))
        XCTAssertEqual(Set(event.payload.keys), ["kind", "width", "height", "ref", "jpeg"])
        XCTAssertEqual(event.event_id, try item.visualEvent(client: "A", jpeg: jpeg).event_id)
        XCTAssertNotEqual(event.event_id, try item.event(client: "A", share: PhotoSharing()).event_id)
        XCTAssertThrowsError(try item.visualEvent(client: "A", jpeg: Data()))
        XCTAssertThrowsError(try item.visualEvent(client: "A", jpeg: Data(count: 128 * 1024 + 1)))
        XCTAssertFalse(Config.hasCapability("phone.visual", in: "infinito:device infinito:device:phone.photos"))
    }

    func testOnlyChosenFieldsAndRoundedValidGPS() throws {
        let share = PhotoSharing(location: true, text: "Taller", labels: "bike")
        let fields = photo().payload(client: "A", share: share)
        XCTAssertEqual(fields["lat"], .double(40.1235))
        XCTAssertEqual(fields["lon"], .double(-3.9877))
        XCTAssertEqual(fields["ocr"], .string("Taller"))
        XCTAssertEqual(fields["labels"], .string("bike"))
        XCTAssertNil(photo(latitude: 91).payload(client: "A", share: share)["lat"])
        XCTAssertNil(photo(longitude: nil).payload(client: "A", share: share)["lon"])
        XCTAssertNotEqual(try photo().fingerprint(client: "A", share: share),
                          try photo().fingerprint(client: "A", share: PhotoSharing()))
    }

    func testTextAndMissingDates() {
        XCTAssertEqual(PhotoSharing.clean("  Hola\n\t mundo ", limit: 6), "Hola m")
        XCTAssertEqual(PhotoSharing.clean("    ", limit: 1000), "")
        XCTAssertFalse(photo(date: nil).canSend)
        XCTAssertFalse(photo(date: .distantFuture).canSend)
        XCTAssertFalse(photo(date: .distantPast).canSend)
    }

    func testConfirmedReceiptsSurviveRestartAndAreScoped() async throws {
        let ledger = receipts()
        let first = PhotoSync(receipts: ledger)
        let item = photo()
        let result = try await first.send([item], client: "A", share: PhotoSharing(location: true, text: "Taller"),
            validate: { _ in }, current: { true }, deliver: { _, _ in .saved(nil) }, progress: { _ in })
        XCTAssertEqual(result.confirmed, 1)
        XCTAssertTrue(try ledger.load("B").isEmpty)
        let next = PhotoSync(receipts: ledger)
        let resumed = try await next.send([item, photo("next"), photo(date: nil)], client: "A", share: PhotoSharing(),
            validate: { _ in }, current: { true }, deliver: { event, _ in
                XCTAssertEqual(event.payload, self.photo("next").payload(client: "A", share: PhotoSharing()))
                return .saved(nil)
            }, progress: { _ in })
        XCTAssertEqual(resumed, PhotoProgress(confirmed: 1, unchanged: 1, unavailable: 1))
        try await next.signOut(client: "A")
        XCTAssertTrue(try ledger.load("A").isEmpty)
    }

    func testFailedDeliveryLeavesOnlyConfirmedReceipts() async throws {
        let ledger = receipts()
        let sync = PhotoSync(receipts: ledger)
        let ok = try photo().fingerprint(client: "A", share: PhotoSharing())
        do {
            _ = try await sync.send([photo(), photo("second")], client: "A", share: PhotoSharing(),
                validate: { _ in }, current: { true },
                deliver: { event, _ in event.event_id == ok ? .saved(nil) : .waiting }, progress: { _ in })
            XCTFail("No receipt for second photo")
        } catch PhotoIssue.offline {}
        XCTAssertEqual(try ledger.load("A"), [ok])
    }

    func testPermissionChangeStopsBeforeSending() async throws {
        let sync = PhotoSync(receipts: receipts())
        do {
            _ = try await sync.send([photo()], client: "A", share: PhotoSharing(),
                validate: { _ in throw PhotoIssue.changed }, current: { true },
                deliver: { _, _ in XCTFail("No longer allowed"); return .saved(nil) }, progress: { _ in })
            XCTFail("Permission change ignored")
        } catch PhotoIssue.changed {}
    }

    func testCannotBroadcastOCR() async throws {
        let sync = PhotoSync(receipts: receipts())
        do {
            _ = try await sync.send([photo(), photo("second")], client: "A", share: PhotoSharing(text: "OCR"),
                validate: { _ in }, current: { true },
                deliver: { _, _ in XCTFail("Unexpected delivery"); return .saved(nil) }, progress: { _ in })
            XCTFail("Unexpected bulk OCR")
        } catch PhotoIssue.refused {}
    }

    // A sending cut short by leaving the app says so, not «no confirmation from the server», which is only how the
    // cancelled request came back.
    func testStoppedSendingKeepsWhatTheCancellingSaid() {
        XCTAssertEqual(PhotoSendNotice.after(PhotoIssue.offline, cancelled: true, said: PhotoSendNotice.interrupted),
                       PhotoSendNotice.interrupted)
        XCTAssertEqual(PhotoSendNotice.after(CancellationError(), cancelled: false, said: PhotoSendNotice.interrupted),
                       PhotoSendNotice.interrupted)
        XCTAssertEqual(PhotoSendNotice.after(CancellationError(), cancelled: true, said: nil), PhotoSendNotice.stopped)
        XCTAssertNotEqual(PhotoSendNotice.interrupted, PhotoSendNotice.stopped)
    }

    func testFailureOfItsOwnSaysWhy() {
        XCTAssertEqual(PhotoSendNotice.after(PhotoIssue.offline, cancelled: false, said: nil),
                       PhotoIssue.offline.localizedDescription)
        XCTAssertEqual(PhotoSendNotice.after(PhotoIssue.refused, cancelled: false, said: nil),
                       PhotoIssue.refused.localizedDescription)
    }
}

@MainActor
final class ScreenAwakeTests: XCTestCase {
    func testScreenStaysOnWhileAnySendingHoldsIt() {
        var applied: [Bool] = []
        let awake = ScreenAwake(apply: { applied.append($0) })
        XCTAssertFalse(awake.isHeld)
        awake.hold()
        awake.hold()
        XCTAssertEqual(applied, [true])
        XCTAssertTrue(awake.isHeld)
        awake.release()
        XCTAssertEqual(applied, [true], "Another sending still runs")
        awake.release()
        XCTAssertEqual(applied, [true, false])
        XCTAssertFalse(awake.isHeld)
    }

    func testExtraReleaseChangesNothing() {
        var applied: [Bool] = []
        let awake = ScreenAwake(apply: { applied.append($0) })
        awake.release()
        XCTAssertEqual(applied, [])
        awake.hold()
        awake.release()
        awake.release()
        XCTAssertEqual(applied, [true, false])
        awake.hold()
        XCTAssertEqual(applied, [true, false, true])
    }
}
