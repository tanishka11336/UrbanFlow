"""Project paths and analysis defaults. All values are configurable."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "outputs" / "reports"
CHARTS_DIR = ROOT / "outputs" / "charts"

DATASETS = {
    "metr_la": {"title": "METR-LA traffic sensors", "source": "https://zenodo.org/records/5146275"},
    "tomtom": {"title": "TomTom Traffic Index", "source": "https://www.tomtom.com/downloads/traffic-index/"},
    "india_accidents": {"title": "Road Accidents in India 2024",
                        "source": "https://data.opencity.in/dataset/road-accidents-in-india-2024"},
}

# METR-LA distributions encode missing readings as 0.
ZERO_SPEED_IS_MISSING = True
METR_SPEED_UNIT = "mph"          # verify against the distribution you download
LOW_SPEED_THRESHOLD = 30.0       # project-defined proxy, NOT an official congestion score
RUSH_HOURS = ((7, 10), (16, 19))  # [start, end) local hours
MOVING_AVERAGE_WINDOW = 12
TEST_FRACTION = 0.2
MIN_FORECAST_POINTS = 100

# Shown in the Dataset Explorer. Columns and time coverage are read from the files themselves.
DATA_DICTIONARY = {
    "metr_la": {
        "Description": "Historical traffic-speed readings from road sensors",
        "Units": f"Speed, assumed {METR_SPEED_UNIT} (verify for your distribution)",
        "Geography": "Los Angeles, USA (no sensor coordinates assumed)",
        "Licence / attribution": "Check the terms on the download page; credit the DCRNN authors",
        "Known limitations": "Speed only, not volume; 0 is treated as a missing reading",
    },
    "tomtom": {
        "Description": "City-level traffic indicators",
        "Units": "Speed km/h, congestion %, travel time minutes per 10 km (check file headers)",
        "Geography": "The city named in each file",
        "Licence / attribution": "TomTom Traffic Index; check TomTom's terms before redistributing",
        "Known limitations": "City aggregates; not the METR-LA road network",
    },
    "india_accidents": {
        "Description": "Aggregated official road-accident statistics",
        "Units": "Counts or rates as named in each column header",
        "Geography": "India: states/UTs or large cities",
        "Licence / attribution": "MoRTH via OpenCity; check the licence on the dataset page",
        "Known limitations": "No coordinates, individual timestamps or street-level detail",
    },
}

LIMITATIONS = (
    "METR-LA is historical Los Angeles sensor data, not Indian city data.",
    "TomTom files have their own city-level coverage and are never merged with METR-LA.",
    "Indian accident data are aggregates, without exact coordinates or timestamps.",
    "Traffic speed is not traffic volume; no vehicle counts or road utilisation are calculated.",
    "A low-speed threshold is only a proxy for congestion.",
    "Historical patterns and baseline forecasts are estimates, not guaranteed predictions.",
    "For education and analysis, not emergency response or traffic control.",
)
