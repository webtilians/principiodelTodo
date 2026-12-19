from observatory.ams_startup_budget_dev import NOTES, allowed, select


def test_adaptive_checks_scope_and_never_resurrects_a_decision_or_proposal():
    kept, size = select(NOTES,"resume","A",6,"lanzamiento decisión",460,"adaptive")
    assert kept[0].rid=="id"
    assert all(allowed(n,"A",6) for n in kept)
    assert size==sum(len(n.wire()) for n in kept)<=460


def test_topic_without_resume_uses_the_same_eligible_flat_selector():
    a=select(NOTES,"topic","A",6,"archivo migración",300,"adaptive")
    b=select(NOTES[::-1],"topic","A",6,"archivo migración",300,"flat-valid")
    assert a==b
