# Limitations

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
