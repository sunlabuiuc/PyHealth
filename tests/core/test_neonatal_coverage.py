"""Synthetic coverage tests for BTY-115. Zhaojie Chai (@ZhaojieC)."""

import pytest

from pyhealth.benchmarks.neonatal_coverage import NeonatalStay, neonatal_coverage

H = 3600
STAY = NeonatalStay("a", "h", H, 8 * H, 96 * H)
FIRST = ("a", "h", 2 * H, 6 * H)


def check(*times, courses=(FIRST,), stay=STAY):
    return neonatal_coverage([stay], courses, [("a", "h", t, 2.0) for t in times])


@pytest.mark.parametrize(
    ("t", "during", "follow"),
    [
        (2 * H - 1, 0, 0),
        (2 * H, 1, 0),
        (6 * H, 1, 0),
        (6 * H + 1, 0, 1),
        (78 * H, 0, 1),
        (78 * H + 1, 0, 0),
    ],
)
def test_boundaries(t, during, follow):
    r = check(t)
    assert (r["on_therapy"], r["follow_up"], r["both_windows"]) == (during, follow, 0)


def test_duplicates_order_and_denominators():
    other = NeonatalStay("b", "k", 0, H, 2 * H)
    tsb = [("a", "h", 7 * H, 2), ("a", "h", 3 * H, 3)]
    r = neonatal_coverage([other, STAY], [FIRST, FIRST], tsb + tsb)
    assert r == {
        "infants": 2,
        "recorded_course": 1,
        "index_course": 1,
        "on_therapy": 1,
        "follow_up": 1,
        "both_windows": 1,
    }


def test_no_cross_infant_or_readmission_join():
    tsb = [("a", "h", 3 * H, 2), ("a", "other", 7 * H, 3), ("other", "h", 7 * H, 3)]
    r = neonatal_coverage([STAY], [FIRST], tsb)
    assert r["on_therapy"] == 1
    assert r["follow_up"] == 0


def test_stop_at_next_start_even_when_second_stop_missing():
    courses = [("a", "h", 9 * H, None), FIRST]
    assert check(6 * H, 9 * H, courses=courses)["both_windows"] == 0
    assert check(6 * H, 9 * H - 1, courses=courses)["both_windows"] == 1


def test_post_icu_measurements_end_at_discharge():
    stay = STAY._replace(discharge=9 * H)
    assert check(9 * H, stay=stay)["follow_up"] == 1
    assert check(9 * H + 1, stay=stay)["follow_up"] == 0


@pytest.mark.parametrize(
    "event",
    [(0, H), (H, None), (H, 3 * H), (2 * H, 5 * H), (6 * H, 7 * H), (3 * H, None)],
)
def test_ambiguous_or_earlier_course_cannot_be_skipped(event):
    courses = [FIRST, ("a", "h", *event)]
    for rows in (courses, courses[::-1]):
        assert check(3 * H, 7 * H, courses=rows)["index_course"] == 0


def test_missing_stop_or_course_spanning_icu_exit():
    for end in (None, 9 * H):
        r = check(3 * H, 7 * H, courses=[("a", "h", 2 * H, end)])
        assert r["recorded_course"] == 1
        assert r["index_course"] == 0


@pytest.mark.parametrize("value", [None, -1, 0, float("nan"), float("inf"), True])
def test_invalid_tsb(value):
    with pytest.raises(ValueError):
        neonatal_coverage([STAY], [FIRST], [("a", "h", 7 * H, value)])


def test_invalid_join_and_time():
    with pytest.raises(ValueError):
        check(-1)
    with pytest.raises(ValueError):
        check(1, stay=STAY._replace(discharge=H))
    with pytest.raises(ValueError):
        neonatal_coverage([STAY, STAY._replace(admission="readmit")], [], [])
    with pytest.raises(ValueError):
        check(1, courses=[("a", "h", 4, 4)])
    with pytest.raises(ValueError):
        check(1, courses=[("a", "", 1, 2)])
