from scripts.bemula100_r2f_replay import fragile, policy


def test_fragment_guard():
    assert fragile("Also,")
    assert fragile(", OR change orders")
    assert not fragile("and we leave")


def test_same_words_different_contexts():
    parents = [(0, 0, 0, 10, "a"), (1, 1, 0, 10, "b")]
    children = [(0, 0, 0, 4, "Also"), (0, 0, 4, 10, "a b cd"),
                (1, 1, 0, 6, "a b cd"), (1, 1, 6, 10, "next")]
    scores = {"a": .49, "b": .5, "Also": .2, "a b cd": .5, "next": .2}

    def decisions(guard, veto):
        arm = policy(parents, children, scores, guard, veto)
        assert [p[:4] for p in arm] == [p[:4] for p in children]
        return [p[-1] for p in arm]

    assert decisions(False, False) == [False, True, True, False]
    assert decisions(False, True) == [False, False, True, False]
    assert decisions(True, False) == decisions(True, True) == [False, False, True, True]
