# UrbanFlow
Multi-source urban traffic and mobility analytics on **historical** public datasets.

> Historical dataset analysis — not a live traffic monitoring system.

## Setup (Python 3.10+)
Windows PowerShell:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Command line (cleans data into `data/processed/`, writes `outputs/reports/findings.csv`): `python main.py`
Tests: `python -m pytest`

## Add the data
No data ships with the project. See `data/DATA_SOURCES.md`:
`data/raw/metr_la/`, `data/raw/tomtom/`, `data/raw/india_accidents/`.
Each page works as soon as its own dataset is present. Expected columns: `docs/DATA_DICTIONARY.md`.

## Features
Overview · Dataset Explorer · Traffic & Sensor Analysis · Congestion Analysis · Traffic Forecasting ·
India Accident Intelligence · City Comparison · Reports & Data Quality (CSV and Excel downloads).

## Settings
Edit `config/settings.py` for the speed unit, low-speed threshold, rush hours and test fraction.
Methods: `docs/METHODOLOGY.md`.

## Limitations
- METR-LA is historical Los Angeles sensor data, not Indian city data.
- TomTom files have their own city-level coverage and are never merged with METR-LA.
- Indian accident data are aggregates, without exact coordinates or timestamps.
- Traffic speed is not traffic volume; no vehicle counts or road utilisation are calculated.
- A low-speed threshold is only a proxy for congestion.
- Historical patterns and baseline forecasts are estimates, not guaranteed predictions.
- For education and analysis, not emergency response or traffic control.
- Loaders were written from the specification and tested on test-only fixtures, not on the real
  downloads. A file with a different layout may be rejected with a message.
- PDF tables are not parsed. If a table exists only as PDF, extract it to CSV, document the method
  and verify the values by hand.
- METR-LA is loaded fully into memory (about 7 million readings for the commonly described size).
