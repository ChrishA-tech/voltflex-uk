"""Save today's carbon forecast before the night begins, because the API overwrites it later.

    python -m src.agents.forecast_archive

Writes data/issued-forecasts/<today>.json. An existing file is never replaced: the point is to keep what was
published at the time.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.agents.charging_market import API, ARCHIVE, GridDataError, fetch_json


def save(now: datetime, folder: Path = ARCHIVE, fetch=fetch_json) -> Path | None:
    path = folder / f"{now:%Y-%m-%d}.json"
    if path.exists():
        return None
    url = f"{API}/{now:%Y-%m-%dT%H:%MZ}/fw48h"
    rows = fetch(url).get("data", [])
    forecast = {r["from"]: r["intensity"]["forecast"] for r in rows if r["intensity"].get("forecast") is not None}
    if len(forecast) < 48:
        raise GridDataError(f"the forecast covers only {len(forecast)} half-hours")
    folder.mkdir(parents=True, exist_ok=True)
    record = {"saved_at": now.isoformat(timespec="seconds"), "source": url, "forecast": forecast}
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(save(datetime.now(timezone.utc)) or "already saved today")
