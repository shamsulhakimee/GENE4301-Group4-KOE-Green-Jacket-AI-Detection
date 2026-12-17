from compliance import NoJacketAlerter


def test_alert_fires_once_after_threshold():
    a = NoJacketAlerter(alert_after=10)
    assert a.update(1, wearing=False, now=0) is None
    assert a.update(1, wearing=False, now=9.9) is None
    assert a.update(1, wearing=False, now=10) == 10
    assert a.is_alerting(1)
    assert a.update(1, wearing=False, now=30) is None   # no repeat for the same streak


def test_putting_the_jacket_on_resets_the_timer():
    a = NoJacketAlerter(alert_after=5)
    a.update(1, wearing=False, now=0)
    assert a.update(1, wearing=False, now=5) == 5
    a.update(1, wearing=True, now=6)
    assert not a.is_alerting(1)
    assert a.update(1, wearing=False, now=7) is None
    assert a.update(1, wearing=False, now=12) == 5


def test_untracked_people_never_alert():
    assert NoJacketAlerter(alert_after=0).update(None, wearing=False, now=100) is None


def test_short_gap_keeps_the_timer():
    a = NoJacketAlerter(alert_after=10, forget_after=2)
    a.update(1, wearing=False, now=0)
    a.update(1, wearing=False, now=8)
    a.prune(now=9.5)                                    # hidden for 1.5 s
    assert a.update(1, wearing=False, now=10) == 10


def test_long_absence_restarts_the_timer():
    a = NoJacketAlerter(alert_after=10, forget_after=2)
    a.update(1, wearing=False, now=0)
    a.prune(now=3)
    assert a.update(1, wearing=False, now=10) is None
