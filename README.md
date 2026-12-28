# VoltFlex UK

Real-Time UK Grid Balancing, EV & Battery Dispatch Optimization, and NESO/Ofgem Flexibility Copilot.

## Architecture

- **Live UK Grid & Agile Connectors (`src/ingestion/live_grid_connectors.py`)**: Real-time ingestion from the National Grid ESO Regional Carbon Intensity API (`https://api.carbonintensity.org.uk/regional`) and Octopus Energy Open Tariff API (`AGILE-24-10-01`) across all 14 UK DNO regions with `tenacity` retries and `LIVE_GRID_FEED_DEGRADED` offline fallback.
- **Ingestion Contracts & GDPR (`src/ingestion/grid_telemetry.py`)**: Pandera physical-bound contracts (`GridTelemetrySchema`), UK GDPR smart-meter MPAN HMAC-SHA256 pseudonymisation, DuckDB persistence, and Parquet Dead-Letter Quarantine.
- **Curtailment & Plunge Analytics (`src/analytics/curtailment_detector.py`)**: Wind curtailment windows, negative Octopus Agile plunge-pricing regimes, and DNO substation transformer headroom across the 14 UK DNO regions.
- **Forecasting & RL Dispatch (`src/models/forecast_and_dispatch.py`)**: Multi-horizon LightGBM + MAPIE 90% conformal regressors for half-hourly regional carbon intensity (`gCO2/kWh`) and Agile import prices (`p/kWh`) with blocked time-series CV and MLflow SQLite tracking (`sqlite:///mlruns/mlflow.db`), paired with `EVBatteryDispatchNet` (PyTorch Policy-Gradient dispatch optimizer enforcing G98/G99 thermal current limits).
- **Error Analysis (`src/evaluation/error_analysis.py`)**: Automated audit generating `docs/ERROR_ANALYSIS_REPORT.md` across `Dunkelflaute Peak`, `Wind Curtailment Plunge`, and `Normal` grid regimes.
- **Flexibility Copilot (`src/agents/flexibility_copilot.py`)**: Guardrailed LangGraph workflow loading statutory `.pdf`, `.md`, and `.txt` documents from `data/regulatory_docs/` into BM25 + TF-IDF hybrid retrieval over NESO DFS, Ofgem G98/G99 (`3.68 kW` single-phase), and Smart Export Guarantee rules, with citation-verifier judge node and deterministic G98/G99 safety interlock fallback.
- **Serving & Dashboard (`src/app/main.py` & `src/app/dashboard.py`)**: FastAPI service (`/health`, `/optimize-dispatch`, `/flexibility-copilot`) and Streamlit live grid & EV dispatch command center.
- **300-Skill Matrix (`docs/SKILLS_MATRIX.md`)**: Comprehensive mapping of 300 capabilities across streaming, spatial DNO analytics, conformal forecasting, RL dispatch, LangGraph RAG, and MLOps.

## Multi-agent charging simulation

**Question:** if every electric car charges when the grid is cleanest, does the street still have power?

Each of 200 homes is an agent with a private arrival time, departure time and energy need, sharing one 300 kW feeder. Agents plan on the grid's measured carbon curve from the **night before**, which is fully known at noon, and are scored on what was then measured. The data is live from the [GB Carbon Intensity API](https://carbonintensity.org.uk/). The rules are fixed; no learning or language model is involved.

Live run retrieved 2026-12-28T14:49:21Z: 34 nights between 2026-11-16 and 2026-12-26, 5 groups of cars each, averages per night. Intervals are 95% over nights.

| Strategy | Measured CO2 (kg) | Saved | Feeder peak (kW, limit 300) | Overloaded half-hours per night |
|---|---:|---:|---:|---:|
| Charge on arrival | 332.5 | 0.0% | 503 | 6.4 |
| Selfish agents | 252.2 | 26.7% (19 to 35) | 1361 | 4.2 |
| **Coordinated agents** | 256.5 | 25.5% (18 to 33) | 300 | 0.0 |
| Coordinated, 10% refuse to take part | 256.6 | 25.5% (18 to 33) | 300 | 0.0 |
| Coordinated, 30% refuse to take part | 255.8 | 25.7% (18 to 33) | 418 | 1.7 |
| Central planner | 256.7 | 25.4% (18 to 33) | 300 | 0.0 |

- **Acting alone saves carbon and overloads the feeder.** Selfish agents all pick the same hours, so the peak is over four times the limit.
- **Taking turns fixes it.** Each car replans seeing only the room left in each half-hour. Nobody shares arrival, departure or energy need. The plans settle in 2 rounds and match a planner that knows everything to within 1%.
- **It tolerates some refusals.** The limit holds when 10% of cars ignore the scheme and breaks at 30%.
- **Some nights go wrong.** When the weather changes, yesterday is a poor guide. The worst single run produced 19.5% **more** CO2 than charging on arrival.

### Correction, 28 Dec 2026: the forecast was not known in advance

The first version planned on the API's stored forecast and reported 30.0% over 10 nights. The API [overwrites old forecasts](https://github.com/nmpowell/carbon-intensity-forecast-tracking) with later revisions, so that forecast can contain information nobody had when the cars plugged in. The table above uses only what was known at noon.

| Planning signal | Known in advance? | Average error (g/kWh) | Coordinated agents save |
|---|---|---:|---:|
| Night before | Yes | 33.9 | 25.5% |
| Stored forecast | No | 11.0 | 25.1% |

On these nights the two give the same average saving, though the stored forecast has far fewer bad nights (worst run -1.0%). From 28 December a [daily workflow](.github/workflows/save-forecast.yml) saves each forecast before the evening it covers. Once five nights are saved, the simulation reports them as a third signal.

Limits: the cars and the feeder are simulated, every agent sees the same signal, and 8 nights with gaps were dropped. Every car's need is met in all strategies.

```bash
python -m src.agents.charging_market --out charging-market.json   # needs only numpy and scipy
pytest -q tests/test_charging_market.py
```

CI repeats the live run on every push. This run is saved in [`results/charging-market.json`](results/charging-market.json).

## Quickstart

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]" streamlit tabulate

# Run live UK grid & Octopus Agile end-to-end pipeline (falls back gracefully if offline)
python -m src.run_pipeline --live

# Or run deterministic offline synthetic mode with 3% injected quarantine rows
python -m src.run_pipeline --no-live

# Launch FastAPI service or Streamlit live command center
uvicorn src.app.main:app --host 0.0.0.0 --port 8000
streamlit run src/app/dashboard.py

# Run verification suite
pytest -v
ruff check src tests
```


## Interactive decision replay

Explore [the dashboard](https://chrisha-tech.github.io/replay/?project=voltflex-uk) or reproduce the [scenario benchmark and error analysis](replay/README.md). The bundled replay uses synthetic scenarios.
