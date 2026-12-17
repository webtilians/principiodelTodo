from observatory.mam_cancel_withdraw_dev import A,B,C,W,R,choose,evaluate


def test_cancellation_of_plan_is_not_withdrawal_of_active_version():
    assert choose((A,B,C),7,7,"typed")==("digital",("a","c"))
    assert choose((A,B,W),7,7,"typed")==("unconfirmed",("b","w"))
    assert choose((A,B,W,R),7,7,"typed")==("digital",("r",))


def test_typed_matches_fixture_without_unproved_restoration():
    result=evaluate()
    assert result["arms"]["typed"]=={"exact":result["runs_per_arm"],"unproved_restoration":0}
