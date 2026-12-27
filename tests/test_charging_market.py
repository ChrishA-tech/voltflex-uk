"""Checks on the multi-agent charging simulation. The carbon curve here is test-only."""

import numpy as np
import pytest

from src.agents import charging_market as m


@pytest.fixture(scope="module")
def night():
    hours = np.arange(m.SLOTS) / 2
    curve = 150 + 60 * np.cos((hours - 6) / 24 * 4 * np.pi)
    return m.Night("test", curve, curve + 5)


@pytest.fixture(scope="module")
def cars():
    return m.make_cars(np.random.default_rng(0))


def within_limits(plans, cars):
    for plan, car in zip(plans, cars):
        assert plan.max() <= m.PER_SLOT + 1e-6
        assert plan[: car.arrive].sum() == plan[car.leave :].sum() == pytest.approx(0)
        assert plan.sum() <= car.need_kwh + 1e-6


def test_every_strategy_respects_each_car(night, cars):
    rng = np.random.default_rng(1)
    for plans in (
        m.on_arrival(cars, night.forecast),
        m.selfish(cars, night.forecast),
        m.coordinated(cars, night.forecast, rng)[0],
        m.central_optimum(cars, night.forecast),
    ):
        within_limits(plans, cars)


def test_selfish_agents_overload_the_feeder_and_coordinated_ones_do_not(night, cars):
    herd = m.measure(m.selfish(cars, night.forecast), cars, night)
    joint = m.measure(m.coordinated(cars, night.forecast, np.random.default_rng(1))[0], cars, night)
    assert herd["peak_kw"] > m.FEEDER_KW
    assert joint["peak_kw"] <= m.FEEDER_KW + 1e-6
    assert joint["unmet_percent"] == pytest.approx(0, abs=0.5)


def test_no_plan_within_the_limit_beats_the_central_optimum(night, cars):
    best = m.central_optimum(cars, night.forecast)
    joint, rounds = m.coordinated(cars, night.forecast, np.random.default_rng(1))
    assert (best.sum(axis=0) <= m.FEEDER_SLOT + 1e-6).all()
    assert best.sum(axis=0) @ night.forecast <= joint.sum(axis=0) @ night.forecast + 1e-6
    assert rounds < 20


def feed(slots, broken=()):
    start = m.datetime(2026, 1, 1, 12)
    return {
        "data": [
            {
                "from": (start + m.timedelta(minutes=30 * i)).strftime("%Y-%m-%dT%H:%MZ"),
                "intensity": {"forecast": 100 + i, "actual": None if i in broken else 101 + i},
            }
            for i in range(slots)
        ]
    }


def test_nights_with_gaps_are_dropped_and_counted():
    nights, dropped = m.parse_nights(feed(96, broken=[50]))
    assert [n.start for n in nights] == ["2026-01-01"] and dropped == 1
    gap = feed(144)
    del gap["data"][48:96]  # a whole night missing from the feed
    nights, dropped = m.parse_nights(gap)
    assert [n.start for n in nights] == ["2026-01-01", "2026-01-03"] and dropped == 1
    with pytest.raises(m.GridDataError):
        m.parse_nights({"data": []})


def test_fetch_gives_up_with_a_clear_error(monkeypatch):
    calls = []

    def down(request, timeout):
        calls.append(1)
        raise TimeoutError("no answer")

    monkeypatch.setattr(m.urllib.request, "urlopen", down)
    with pytest.raises(m.GridDataError, match="cannot read"):
        m.fetch_json("https://example.test", attempts=3, sleep=lambda s: None)
    assert len(calls) == 3
