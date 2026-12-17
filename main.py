"""Command line: detect datasets, clean them, and write processed files and a findings report."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from config import settings
from urbanflow import pipeline
from urbanflow.analytics import accidents, city_comparison
from urbanflow.data import loaders
from urbanflow.preprocessing import transforms
from urbanflow.reporting import report_generator as reports

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("urbanflow")


def main() -> None:
    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    findings = []
    found = {
        key: pipeline.metr_timeseries_files(settings.RAW_DIR / key) if key == "metr_la"
        else loaders.discover(settings.RAW_DIR / key)
        for key in settings.DATASETS
    }
    for key, paths in found.items():
        log.info("%s: %s", key, ", ".join(p.name for p in paths) or "no files (see data/DATA_SOURCES.md)")

    for path in found["metr_la"]:
        try:
            wide, summary = pipeline.load_metr(path, settings.ZERO_SPEED_IS_MISSING)
        except (loaders.DataLoadError, ValueError) as exc:
            log.error("%s: %s", path.name, exc)
            continue
        log.info("Cleaning summary for %s: %s", path.name, summary)
        transforms.wide_to_long(wide).to_csv(settings.PROCESSED_DIR / f"{path.stem}_long.csv", index=False)
        findings += reports.traffic_findings(wide, settings.LOW_SPEED_THRESHOLD, settings.METR_SPEED_UNIT)

    table, messages = pipeline.load_tomtom(found["tomtom"])
    for message in messages:
        log.warning(message)
    if table is not None:
        table.to_csv(settings.PROCESSED_DIR / "tomtom_clean.csv", index=False)
        try:
            findings += reports.city_findings(
                city_comparison.city_summary(city_comparison.common_period(table)))
        except ValueError as exc:
            log.warning("TomTom comparison skipped: %s", exc)

    for path in found["india_accidents"]:
        try:
            data, summary = pipeline.load_accident_table(path)
        except loaders.DataLoadError as exc:
            log.error(str(exc))
            continue
        data.to_csv(settings.PROCESSED_DIR / f"{path.stem}_clean.csv", index=False)
        log.info("Cleaning summary for %s: %s", path.name, summary)
        labels, values = accidents.label_columns(data), accidents.value_columns(data)
        if labels and values:
            # Report the last numeric column; choose another in the dashboard if needed.
            ranked = accidents.ranking(data, labels[0], values[-1])
            findings += reports.accident_findings(ranked, labels[0], values[-1], path.name)

    if findings:
        output = settings.REPORTS_DIR / "findings.csv"
        reports.report_frame(findings).to_csv(output, index=False)
        log.info("Wrote %s", output)
        for finding in findings:
            log.info(finding)
    else:
        log.info("No data loaded, so no findings were produced.")


if __name__ == "__main__":
    main()
