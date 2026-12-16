from scripts.bemula100_r2f_focus import MODES, premises


def test_focus_respects_parent_offsets():
    packet = {"turns": ["xxI left, but we stayed.yy"], "spans": [(0, 2, 24)]}
    arms = {mode: list(premises(packet, mode)) for mode in MODES}
    for parts in arms.values():
        assert [p[:4] for p in parts] == [(0, 0, 2, 8), (0, 0, 8, 24)]
    assert [p[-1] for p in arms["context"]] == [
        "[I left], but we stayed.", "I left[, but we stayed.]"]
    assert arms["marked"][1][-1] == "[, but we stayed.]"
    assert arms["unmarked"][1][-1] == "I left, but we stayed."


def test_unsplit_premise_stays_raw():
    packet = {"turns": ["One."], "spans": [(0, 0, 4)]}
    for mode in MODES:
        assert list(premises(packet, mode)) == [(0, 0, 0, 4, "One.")]
