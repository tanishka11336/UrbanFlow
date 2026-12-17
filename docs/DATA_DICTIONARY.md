# Data dictionary

Real files have **not yet been inspected**. The layouts below are what the code accepts.
After downloading, use *Dataset Explorer → Download column table* and add the actual columns here.
Source, units, geography, licence and limitations are in `config/settings.py` (`DATA_DICTIONARY`).
Time coverage is read from the file.

## METR-LA
- Wide: a timestamp column (or HDF5/Parquet datetime index) plus one numeric column per sensor.
- Long: `timestamp`, `sensor_id` (or `node_id`), `speed` (or `value`).
- Processed output: `timestamp, sensor_id, speed`. Unit assumed mph.

## TomTom
Column names are matched after lower-casing and replacing punctuation with `_`.

| UrbanFlow field | Matched when the source name | Unit |
|---|---|---|
| speed | contains `speed` (not `free`) | km/h (mph converted) |
| free_flow_speed | contains `free` and `speed` | km/h |
| congestion_level | contains `congestion` | % |
| travel_time_per_10km | contains `travel` and `10` | minutes |
| city | `city`, `city_name`, else file name | |
| timestamp | `timestamp`, `datetime`, or `date` + `time`/`hour` | |

## India accidents
Any table with at least one text column (state/UT or category) and one numeric column.
Headers are kept as published. A column named `Year`, or a single year inside a header
(for example `Accidents 2022`), enables year filtering or comparison.
Rows starting with "Total" (also "Grand Total", "All India") are excluded from rankings.
