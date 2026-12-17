# Methodology

## Value types
- **Measured:** speed readings, TomTom fields, reported accident figures.
- **Derived:** means, percentiles, shares, ratios, year-over-year change.
- **Estimates:** baseline forecasts.

## Cleaning
Exact duplicate rows are removed and counted (METR-LA and India; TomTom duplicates are dropped).
Repeated timestamp/sensor keys keep the first value. Unparseable timestamps and invalid numbers
are counted. Missing values stay missing. METR-LA negative values, and zeros by default, are
treated as missing (zero is the usual missing marker in this dataset; it can be switched off).
Raw files are never modified.

## Low-speed proxy (METR-LA)
`share = readings below threshold / non-missing readings × 100`.
Default threshold 30 mph, configurable, project-defined. Rush hours 07:00–10:00 and 16:00–19:00.

## Forecasting
The series is placed on its most common time step. The last 20% of the timeline is the test period.
For horizon h: naive = y[t−h]; moving average = mean of the window ending at t−h; seasonal naive =
value 7 days earlier (needs more than two weeks of history). All methods are scored on the same
timestamps. `MAE = mean(|e|)`, `RMSE = sqrt(mean(e²))`. At least 100 observations are required.
Predictions are rolling: each uses the actual history up to t−h.

## Accidents
`change % = (later − earlier) / earlier × 100`. `per_100 = numerator / denominator × 100`.
The code blocks ratios whose headers name different years; you must confirm definitions match.

## City comparison
Speeds are converted to km/h when the header says mph. Comparisons use the date range that all
selected cities cover (this does not correct for gaps inside that range).
