"""Data-backed findings and CSV / Excel report export. Nothing here is hardcoded."""
import io

import pandas as pd

from ..analytics import congestion, traffic


def traffic_findings(wide, threshold: float, unit: str) -> list[str]:
    stats = traffic.overall_stats(wide)
    if not stats:
        return ["METR-LA: the selection contains no speed readings."]
    sensors = traffic.sensor_stats(wide).dropna(subset=["mean"])
    out = [f"METR-LA: {stats['readings']:,} readings, mean speed {stats['mean']:.1f} {unit}, "
           f"median {stats['median']:.1f} {unit} (measured)."]
    out.append("Lowest average speed sensors: " + ", ".join(
        f"{r['sensor_id']} ({r['mean']:.1f} {unit})"
        for _, r in sensors.head(5).iterrows()) + ".")
    hours = traffic.period_stats(wide, "hour")
    slow = hours.loc[hours["mean"].idxmin()]
    out.append(f"Slowest hour of day: {int(slow['hour']):02d}:00 (mean {slow['mean']:.1f} {unit}).")
    share = congestion.low_speed_share(wide, threshold, "hour").dropna()
    out.append(f"Highest low-speed share: {share.idxmax():02d}:00, {share.max():.1f}% of readings below "
               f"{threshold:g} {unit} (project-defined proxy, not an official congestion score).")
    out.append(f"Data quality: {wide.isna().to_numpy().mean() * 100:.1f}% of sensor-time cells are missing.")
    return out


def city_findings(summary: pd.DataFrame) -> list[str]:
    if "congestion_level" not in summary or summary["congestion_level"].count() < 2:
        return ["TomTom: fewer than two cities have comparable congestion levels."]
    top = summary.loc[summary["congestion_level"].idxmax()]
    return [f"TomTom: highest mean congestion level over the common period is {top['city']} "
            f"({top['congestion_level']:.1f}%, source-provided measure)."]


def accident_findings(ranked: pd.DataFrame, label: str, value: str, source: str) -> list[str]:
    if ranked.empty:
        return []
    top = ranked.iloc[0]
    return [f"India ({source}): highest '{value}' is {top[label]} with {top[value]:,.0f} (reported aggregate)."]


def report_frame(findings: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"finding": findings})


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Excel workbook in memory; requires openpyxl."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    return buffer.getvalue()
