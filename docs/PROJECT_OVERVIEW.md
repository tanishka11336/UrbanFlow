# Project overview

UrbanFlow is a historical, dataset-driven analytics project. It is not a live monitoring system.

Flow: `data/raw` → loaders → cleaning/transforms → analytics → charts and reports → `app.py` / `main.py`.

| Package | Role |
|---|---|
| `data` | Read files, profile them |
| `preprocessing` | Names, duplicates, numbers, timestamps, METR-LA reshaping |
| `analytics` | Traffic, low-speed proxy, forecasting, accidents, city comparison |
| `visualization` | Matplotlib figures |
| `reporting` | Findings, CSV and Excel export |
| `pipeline.py` | Load-and-clean steps shared by dashboard and command line |
