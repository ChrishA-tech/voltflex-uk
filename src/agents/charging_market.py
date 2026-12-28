"""Multi-agent simulation: 200 homes charge electric cars overnight behind one shared feeder.

Each car is an agent with private needs (arrival, departure, energy). All agents want low-carbon
electricity, but if each one simply picks the cleanest hours they all pick the same hours and overload
the feeder. The simulation measures that and tests a simple way for the agents to coordinate.

Carbon intensity is live, from the GB Carbon Intensity API, and plans are scored on the measured value. The
cars themselves are simulated.

What the agents may know matters. The API overwrites old forecasts with later revisions, so its stored forecast
for a past night can contain information nobody had when the cars plugged in. Three planning signals are kept apart:

    previous night   the measured curve of the night before, fully known at noon. This is the headline.
    issued forecast  the forecast as published around noon, saved daily by forecast_archive.py since 28 Dec 2026.
    stored forecast  the API's last revision. Not available in advance, so it is only an upper reference.

    python -m src.agents.charging_market --out charging-market.json
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

API = "https://api.carbonintensity.org.uk/intensity"
ARCHIVE = Path(__file__).resolve().parents[2] / "data" / "issued-forecasts"
DAYS = 42
SLOTS = 48  # half-hours in a night, which runs from noon to noon
CHARGER_KW = 7.4
CARS = 200
FEEDER_KW = 300.0
PER_SLOT = CHARGER_KW / 2  # kWh one car can take in a half-hour
FEEDER_SLOT = FEEDER_KW / 2


class GridDataError(RuntimeError):
    """The live source is unreachable or its data is unusable. There is no fallback data."""


@dataclass(frozen=True)
class Night:
    start: str
    forecast: np.ndarray  # gCO2 per kWh, one value per half-hour; the API's last revision
    actual: np.ndarray
    previous: np.ndarray | None = None  # measured the night before
    issued: np.ndarray | None = None  # forecast saved around noon, before the night began


@dataclass(frozen=True)
class Car:
    arrive: int
    leave: int
    need_kwh: float


def fetch_json(url: str, attempts: int = 4, sleep=time.sleep) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "voltflex-uk"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except (OSError, json.JSONDecodeError) as e:
            permanent = isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429
            if permanent or attempt == attempts - 1:
                raise GridDataError(f"cannot read {url}: {e}") from e
            sleep(2**attempt)
    raise AssertionError("unreachable")


def parse_nights(payload: dict) -> tuple[list[Night], int]:
    """Split the feed into noon-to-noon nights. Returns the complete nights and how many were dropped."""
    by_time = {row["from"]: row["intensity"] for row in payload.get("data", [])}
    if not by_time:
        raise GridDataError("the carbon intensity feed is empty")
    times = [datetime.strptime(k, "%Y-%m-%dT%H:%MZ") for k in by_time]
    noon = min(times).replace(hour=12, minute=0)
    nights, dropped = [], 0
    while noon + timedelta(days=1) <= max(times) + timedelta(minutes=30):
        rows = [by_time.get((noon + timedelta(minutes=30 * s)).strftime("%Y-%m-%dT%H:%MZ")) for s in range(SLOTS)]
        if any(r is None or r.get("forecast") is None or r.get("actual") is None for r in rows):
            dropped += 1
            noon += timedelta(days=1)
            continue
        nights.append(
            Night(
                noon.date().isoformat(),
                np.array([r["forecast"] for r in rows], dtype=float),
                np.array([r["actual"] for r in rows], dtype=float),
            )
        )
        noon += timedelta(days=1)
    return with_known_signals(nights), dropped


def with_known_signals(nights: list[Night], archive: Path = ARCHIVE) -> list[Night]:
    """Attach what was knowable at noon: the night before, if complete, and the saved forecast, if there is one."""
    measured = {n.start: n.actual for n in nights}
    out = []
    for n in nights:
        day_before = (datetime.fromisoformat(n.start) - timedelta(days=1)).date().isoformat()
        out.append(replace(n, previous=measured.get(day_before), issued=read_issued(archive, n.start)))
    return out


def read_issued(archive: Path, start: str) -> np.ndarray | None:
    """The forecast saved before this night began, or None if it was not saved, came too late or has gaps."""
    path = archive / f"{start}.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    noon = datetime.fromisoformat(start).replace(hour=12, tzinfo=timezone.utc)
    if datetime.fromisoformat(saved["saved_at"]) > noon + timedelta(hours=2):  # the first car can arrive at 14:00
        return None
    values = [saved["forecast"].get((noon + timedelta(minutes=30 * s)).strftime("%Y-%m-%dT%H:%MZ")) for s in range(SLOTS)]
    return None if any(v is None for v in values) else np.array(values, dtype=float)


def make_cars(rng: np.random.Generator, n: int = CARS) -> list[Car]:
    """Arrivals centre on 18:00 and departures on 07:30. Every car can finish if it charges throughout."""
    cars = []
    for _ in range(n):
        arrive = int(np.clip(rng.normal(12, 3), 4, 24))
        leave = int(np.clip(rng.normal(39, 2), 32, 46))
        need = float(np.clip(rng.gamma(4, 2.5), 2, 0.8 * (leave - arrive) * PER_SLOT))
        cars.append(Car(arrive, leave, need))
    return cars


def fill(car: Car, order: np.ndarray, room: np.ndarray | None = None) -> np.ndarray:
    """Charge in the given order of slots, up to the charger limit and any room left on the feeder."""
    plan, left = np.zeros(SLOTS), car.need_kwh
    for slot in order:
        if left <= 1e-9:
            break
        if car.arrive <= slot < car.leave:
            limit = PER_SLOT if room is None else min(PER_SLOT, max(room[slot], 0.0))
            plan[slot] = min(limit, left)
            left -= plan[slot]
    return plan


def on_arrival(cars: list[Car], signal: np.ndarray) -> np.ndarray:
    """Nobody plans: every car charges from the moment it is plugged in."""
    return np.array([fill(c, np.arange(SLOTS)) for c in cars])


def selfish(cars: list[Car], signal: np.ndarray) -> np.ndarray:
    """Every car picks the cleanest forecast hours and ignores the others."""
    order = np.argsort(signal, kind="stable")
    return np.array([fill(c, order) for c in cars])


def coordinated(
    cars: list[Car], signal: np.ndarray, rng: np.random.Generator, ignore: float = 0.0, max_rounds: int = 20
) -> tuple[np.ndarray, int]:
    """Cars take turns to replan, seeing only the room left on the feeder in each half-hour.

    No car reveals its arrival, departure or energy need. Stops when a full round changes nothing.
    ``ignore`` is the share of cars that refuse to take part and stay selfish.
    """
    order = np.argsort(signal, kind="stable")
    rebels = set(rng.permutation(len(cars))[: round(ignore * len(cars))].tolist())
    plans = np.array([fill(c, order) if i in rebels else np.zeros(SLOTS) for i, c in enumerate(cars)])
    turns = [i for i in rng.permutation(len(cars)) if i not in rebels]
    for round_number in range(1, max_rounds + 1):
        changed = False
        for i in turns:
            room = FEEDER_SLOT - (plans.sum(axis=0) - plans[i])
            new = fill(cars[i], order, room)
            better = new.sum() > plans[i].sum() + 1e-6 or new @ signal < plans[i] @ signal - 1e-6
            if better:
                plans[i], changed = new, True
        if not changed:
            return plans, round_number
    return plans, max_rounds


def central_optimum(cars: list[Car], signal: np.ndarray) -> np.ndarray:
    """The lowest-carbon plan on the forecast, if one controller knew every car's private needs.

    A linear programme. It is optimal for the forecast only, so measured carbon can land either side of it.
    """
    n = len(cars)
    size = n * SLOTS
    rows = np.repeat(np.arange(n), SLOTS)
    slots = np.tile(np.arange(SLOTS), n)
    ones, columns = np.ones(size), np.arange(size)
    energy = coo_matrix((ones, (rows, columns)), shape=(n, size))
    feeder = coo_matrix((ones, (slots, columns)), shape=(SLOTS, size))
    bounds = [(0, PER_SLOT if c.arrive <= s < c.leave else 0) for c in cars for s in range(SLOTS)]
    solution = linprog(
        np.tile(signal, n),
        A_ub=vstack([feeder]).tocsr(),
        b_ub=np.full(SLOTS, FEEDER_SLOT),
        A_eq=energy.tocsr(),
        b_eq=[c.need_kwh for c in cars],
        bounds=bounds,
        method="highs",
    )
    if not solution.success:
        raise RuntimeError(f"no feasible plan: {solution.message}")
    return solution.x.reshape(n, SLOTS)


def measure(plans: np.ndarray, cars: list[Car], night: Night) -> dict[str, float]:
    load = plans.sum(axis=0)
    needed = sum(c.need_kwh for c in cars)
    return {
        "planned_kg_co2": float(load @ night.forecast) / 1000,
        "kg_co2": float(load @ night.actual) / 1000,
        "g_co2_per_kwh": float(load @ night.actual / load.sum()),
        "peak_kw": float(load.max() * 2),
        "overloaded_half_hours": float((load > FEEDER_SLOT + 1e-6).sum()),
        "unmet_percent": max(0.0, 100 * (needed - float(load.sum())) / needed),
    }


def signal_of(night: Night, name: str) -> np.ndarray | None:
    return {"previous night": night.previous, "issued forecast": night.issued, "stored forecast": night.forecast}[name]


def night_interval(saved: np.ndarray, groups: int, samples: int = 10_000) -> list[float]:
    """95% bootstrap interval over nights, because car groups on the same night share its weather."""
    by_night = saved.reshape(-1, groups).mean(axis=1)
    picks = np.random.default_rng(0).integers(len(by_night), size=(samples, len(by_night)))
    return [round(float(x), 1) for x in np.percentile(by_night[picks].mean(axis=1), [2.5, 97.5])]


def simulate(nights: list[Night], known: str = "stored forecast", seeds: range = range(5)) -> dict:
    """Run every strategy on every night with several random groups of cars, planning on the named signal."""
    runs: dict[str, list[dict[str, float]]] = {}
    rounds = []
    for number, night in enumerate(nights):
        signal = signal_of(night, known)
        assert signal is not None, "choose nights that have this signal"
        for seed in seeds:
            cars = make_cars(np.random.default_rng([seed, number]))
            joint, taken = coordinated(cars, signal, np.random.default_rng([seed, number, 1]))
            rounds.append(taken)
            plans = {
                "charge on arrival": on_arrival(cars, signal),
                "selfish agents": selfish(cars, signal),
                "coordinated agents": joint,
                "central planner": central_optimum(cars, signal),
            }
            for share in (0.1, 0.3):
                rng = np.random.default_rng([seed, number, 2])
                plans[f"coordinated, {share:.0%} refuse"] = coordinated(cars, signal, rng, ignore=share)[0]
            for name, plan in plans.items():
                runs.setdefault(name, []).append(measure(plan, cars, night))
    summary = {
        name: {m: round(float(np.mean([r[m] for r in rows])), 2) for m in rows[0]} for name, rows in runs.items()
    }
    base = np.array([r["kg_co2"] for r in runs["charge on arrival"]])
    for name, rows in runs.items():
        saved = 100 * (1 - np.array([r["kg_co2"] for r in rows]) / base)
        summary[name]["co2_saved_percent"] = round(float(saved.mean()), 1)
        summary[name]["co2_saved_95ci_over_nights"] = night_interval(saved, len(seeds))
        summary[name]["co2_saved_worst_run_percent"] = round(float(saved.min()), 1)
    return {"runs": len(base), "mean_rounds_to_settle": round(float(np.mean(rounds)), 1), "strategies": summary}


def fetch_nights(days: int = DAYS) -> tuple[list[Night], int, list[str]]:
    """The API answers at most 14 days at a time, so ask in 13-day pieces."""
    end = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=1)
    start, rows, urls = end - timedelta(days=days), [], []
    while start < end:
        stop = min(start + timedelta(days=13), end)
        urls.append(f"{API}/{start:%Y-%m-%dT%H:%MZ}/{stop:%Y-%m-%dT%H:%MZ}")
        rows += fetch_json(urls[-1]).get("data", [])
        start = stop
    nights, dropped = parse_nights({"data": rows})
    return nights, dropped, urls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    nights, dropped, urls = fetch_nights()
    usable = [n for n in nights if n.previous is not None]
    if len(usable) < 5:
        raise GridDataError(f"only {len(usable)} usable nights in the feed")
    issued = [n for n in usable if n.issued is not None]
    signals = ["previous night", "stored forecast"] + (["issued forecast"] if len(issued) >= 5 else [])
    report = {
        "sources": urls,
        "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "nights": [n.start for n in usable],
        "nights_dropped": {"gaps in the feed": dropped, "night before missing": len(nights) - len(usable)},
        "nights_with_an_issued_forecast": len(issued),
        "cars": CARS,
        "feeder_kw": FEEDER_KW,
        "headline_signal": "previous night",
        "by_signal": {},
    }
    for name in signals:
        chosen = issued if name == "issued forecast" else usable
        error = np.mean([np.abs(signal_of(n, name) - n.actual).mean() for n in chosen])
        report["by_signal"][name] = {
            "nights": len(chosen), "error_g_per_kwh": round(float(error), 1), **simulate(chosen, name)
        }  # fmt: skip
    text = json.dumps(report, indent=2)
    print("REPORT " + json.dumps(report))
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
