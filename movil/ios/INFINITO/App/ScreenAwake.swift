import UIKit

/// Keeps the screen on while a sending that only runs in the foreground is under way (the photo history's): without
/// it, iOS locks the screen after a minute untouched, the app goes inactive and the sending stops halfway.
/// Each sending holds it and lets it go when it ends, however it ends; the screen locks again as usual once none holds it.
@MainActor
final class ScreenAwake {
    static let shared = ScreenAwake()

    private var holds = 0
    private let apply: @MainActor (Bool) -> Void

    init(apply: @escaping @MainActor (Bool) -> Void = { UIApplication.shared.isIdleTimerDisabled = $0 }) {
        self.apply = apply
    }

    var isHeld: Bool { holds > 0 }

    func hold() {
        holds += 1
        if holds == 1 { apply(true) }
    }

    func release() {
        guard holds > 0 else { return }
        holds -= 1
        if holds == 0 { apply(false) }
    }
}
