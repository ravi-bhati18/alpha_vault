import pytest

from conftest import FakeClock
from vault.client.throttle import Throttle, parse_rate_limit, parse_retry_after


def test_per_second_spacing():
    clock = FakeClock()
    t = Throttle(1.0, 1000, clock=clock, sleep=clock.sleep)
    for _ in range(3):
        t.wait()
    assert clock.sleeps == [pytest.approx(1.0), pytest.approx(1.0)]


def test_per_minute_cap():
    clock = FakeClock()
    t = Throttle(1000.0, 3, clock=clock, sleep=clock.sleep)
    for _ in range(4):
        t.wait()
    assert sum(clock.sleeps) == pytest.approx(60.0, abs=0.01)


def test_minute_window_slides():
    clock = FakeClock()
    t = Throttle(1000.0, 2, clock=clock, sleep=clock.sleep)
    t.wait()
    clock.t += 61
    t.wait()
    t.wait()
    assert sum(clock.sleeps) < 1.0


def _headers(rem_s, rem_m):
    return {
        "x-ratelimit-limit-second": "5",
        "x-ratelimit-remaining-second": str(rem_s),
        "x-ratelimit-limit-minute": "100",
        "x-ratelimit-remaining-minute": str(rem_m),
    }


def test_observe_low_second_budget_sleeps_one_second():
    clock = FakeClock()
    t = Throttle(1.0, 40, min_remaining_second=1, min_remaining_minute=5, clock=clock, sleep=clock.sleep)
    t.wait()                                   # request starts at t = 1000
    clock.t += 0.4                             # response arrives 0.4 s later
    info = t.observe(_headers(0, 50), started=1000.0)
    assert info.remaining_second == 0 and clock.sleeps == []   # observe itself never sleeps
    t.wait()                                   # next request: one second after the previous start
    assert clock.sleeps == [pytest.approx(0.6)]


def test_observe_low_minute_budget_sleeps_a_minute():
    clock = FakeClock()
    t = Throttle(1.0, 40, min_remaining_second=1, min_remaining_minute=5, clock=clock, sleep=clock.sleep)
    t.observe(_headers(3, 5))
    t.wait()
    assert clock.sleeps == [pytest.approx(20.0)]


def test_observe_small_minute_budget_scales_floor():
    clock = FakeClock()
    t = Throttle(1.0, 40, min_remaining_minute=5, clock=clock, sleep=clock.sleep)
    t.observe({"x-ratelimit-limit-minute": "5", "x-ratelimit-remaining-minute": "4"})
    t.wait()
    assert clock.sleeps == []
    t.observe({"x-ratelimit-limit-minute": "5", "x-ratelimit-remaining-minute": "0"})
    t.wait()
    assert clock.sleeps == [pytest.approx(20.0)]


def test_observe_missing_or_bad_headers():
    clock = FakeClock()
    t = Throttle(1.0, 40, clock=clock, sleep=clock.sleep)
    assert t.observe({}) is None
    info = t.observe({"x-ratelimit-remaining-second": "abc", "x-ratelimit-limit-minute": "60"})
    assert info.remaining_second is None and info.limit_minute == 60
    assert clock.sleeps == []


def test_parse_rate_limit_none_when_absent():
    assert parse_rate_limit({"content-type": "application/json"}) is None


@pytest.mark.parametrize("value,expected", [("7", 7.0), ("2.5", 2.5), ("0", 0.0), ("-3", 0.0), (None, None), ("soon", None)])
def test_parse_retry_after(value, expected):
    assert parse_retry_after(value) == expected


def test_parse_retry_after_http_date_in_past_is_zero():
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0
