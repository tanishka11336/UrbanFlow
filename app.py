"""UrbanFlow Mobility Intelligence Dashboard — presentation layer over src/urbanflow."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import pandas as pd
import streamlit as st

from config import settings
from urbanflow import pipeline
from urbanflow.analytics import accidents, city_comparison, congestion, forecasting, traffic
from urbanflow.data import loaders, validation
from urbanflow.reporting import report_generator as reports
from urbanflow.visualization import interactive as viz

NOTE = "Historical dataset analysis — not a live traffic monitoring system."

st.set_page_config(
    page_title="UrbanFlow · Mobility Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global layout & typography */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }
    /* Sidebar brand & navigation rail */
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    .uf-brand {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(16, 185, 129, 0.08));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }
    .uf-brand-title {
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        color: #F8FAFC;
        margin: 0;
    }
    .uf-brand-sub {
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #38BDF8;
        margin-top: 3px;
    }
    /* Navigation radio styled as enterprise menu items */
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 7px 10px;
        margin-bottom: 2px;
        transition: all 0.15s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(30, 41, 59, 0.7);
        border-color: #334155;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] {
        background: rgba(56, 189, 248, 0.12);
        border-color: rgba(56, 189, 248, 0.45);
    }
    /* Header bar & badges */
    .uf-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        padding: 16px 20px;
        background: linear-gradient(90deg, #111827 0%, #0F172A 100%);
        border: 1px solid #1E293B;
        border-radius: 14px;
        margin-bottom: 18px;
    }
    .uf-header h1 {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
    }
    .uf-header p {
        font-size: 0.82rem;
        color: #94A3B8;
        margin: 3px 0 0 0;
    }
    .uf-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        background: rgba(56, 189, 248, 0.12);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .uf-pill-ok {
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border-color: rgba(16, 185, 129, 0.35);
    }
    .uf-pill-warn {
        background: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border-color: rgba(245, 158, 11, 0.35);
    }
    /* Metric KPI cards */
    div[data-testid="stMetric"] {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.18);
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }
    /* Dataset status cards */
    .uf-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 16px 18px;
        height: 100%;
    }
    .uf-card-title {
        font-size: 1rem;
        font-weight: 600;
        color: #F8FAFC;
        margin: 6px 0 4px 0;
    }
    .uf-card-meta {
        font-size: 0.82rem;
        color: #94A3B8;
        line-height: 1.45;
    }
    .uf-section {
        font-size: 1.05rem;
        font-weight: 600;
        color: #E2E8F0;
        border-left: 3px solid #38BDF8;
        padding-left: 10px;
        margin: 18px 0 10px 0;
    }
    /* Clean tabs */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.88rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def stamp(path: Path) -> float:
    return path.stat().st_mtime


@st.cache_data(show_spinner="Loading METR-LA telemetry…")
def cached_metr(path: str, mtime: float, zero_missing: bool):
    return pipeline.load_metr(Path(path), zero_missing)


@st.cache_data(show_spinner="Loading sensor coordinates…")
def cached_sensor_locations(folder: str):
    return pipeline.load_sensor_locations(Path(folder))


@st.cache_data(show_spinner="Loading table…")
def cached_raw(path: str, mtime: float):
    return loaders.read_table(Path(path))


@st.cache_data(show_spinner="Loading TomTom mobility feeds…")
def cached_tomtom(paths: list[str], mtimes: list[float]):
    return pipeline.load_tomtom([Path(p) for p in paths])


def files(key: str) -> list[Path]:
    if key == "metr_la":
        return pipeline.metr_timeseries_files(settings.RAW_DIR / key)
    return loaders.discover(settings.RAW_DIR / key)


def empty_state(key: str) -> None:
    info = settings.DATASETS[key]
    st.info(
        f"**{info['title']} is not loaded.** Download it from {info['source']} and place the "
        f"CSV, Excel, Parquet or HDF5 file(s) in `data/raw/{key}/`, then rerun the app."
    )


def section_title(text: str) -> None:
    st.markdown(f'<div class="uf-section">{text}</div>', unsafe_allow_html=True)


def show_chart(chart) -> None:
    st.altair_chart(chart, width="stretch")


def download(frame: pd.DataFrame, name: str, label: str = "Export CSV") -> None:
    st.download_button(label, frame.to_csv(index=False).encode("utf-8"), name, "text/csv", key=name)


def source_line(path: str, coverage: str = "") -> None:
    text = f"Active Source: `{path}`" + (f"  ·  Coverage: `{coverage}`" if coverage else "")
    st.caption(text)


def metr_selection():
    """Sidebar controls for METR-LA; returns (wide, summary, path) or None."""
    found = files("metr_la")
    if not found:
        empty_state("metr_la")
        return None
    st.sidebar.markdown("---")
    st.sidebar.markdown("**METR-LA Telemetry Filters**")
    path = st.sidebar.selectbox("Time-series file", found, format_func=lambda p: p.name)
    zero = st.sidebar.checkbox("Treat 0 mph as missing", settings.ZERO_SPEED_IS_MISSING)
    try:
        wide, summary = cached_metr(str(path), stamp(path), zero)
    except (loaders.DataLoadError, ValueError) as exc:
        st.error(str(exc))
        return None
    if wide.empty:
        st.warning("The file has no usable rows.")
        return None
    sensors = st.sidebar.multiselect("Filter sensors (empty = all)", list(wide.columns))
    low, high = wide.index.min().date(), wide.index.max().date()
    dates = st.sidebar.date_input("Date range", (low, high), min_value=low, max_value=high)
    start, end = dates if len(dates) == 2 else (dates[0], dates[0])
    selected = traffic.filter_wide(wide, sensors, start, end)
    if not traffic.overall_stats(selected):
        st.warning("No readings match these filters.")
        return None
    source_line(path.name, f"{selected.index.min()} to {selected.index.max()}")
    return selected, summary, path


def threshold_control() -> float:
    threshold = st.sidebar.number_input(
        f"Low-speed threshold ({settings.METR_SPEED_UNIT})",
        min_value=1.0,
        max_value=100.0,
        value=settings.LOW_SPEED_THRESHOLD,
    )
    return float(threshold)


def tomtom_table():
    found = files("tomtom")
    if not found:
        empty_state("tomtom")
        return None
    table, messages = cached_tomtom([str(p) for p in found], [stamp(p) for p in found])
    for message in messages:
        st.warning(message)
    return table


def accident_selection():
    found = files("india_accidents")
    if not found:
        empty_state("india_accidents")
        return None
    st.sidebar.markdown("---")
    st.sidebar.markdown("**India Safety Filters**")
    path = st.sidebar.selectbox("Accident dataset", found, format_func=lambda p: p.name)
    try:
        table, _ = pipeline.load_accident_table(path)
    except loaders.DataLoadError as exc:
        st.error(str(exc))
        return None
    labels, values = accidents.label_columns(table), accidents.value_columns(table)
    if not labels or not values:
        st.warning("This table needs at least one text column and one numeric column.")
        st.dataframe(table, width="stretch")
        return None
    return path, table, labels, values


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_overview():
    st.markdown(
        "Independent urban mobility telemetry across three public benchmarks. "
        "Each dataset preserves its own geographic scope and reporting unit without cross-network merging."
    )

    cols = st.columns(3)
    descriptions = {
        "metr_la": "Los Angeles highway loop-detector speed network (207 nodes, 5-min intervals).",
        "tomtom": "City & county-level speed, free-flow benchmark, congestion index, and travel time.",
        "india_accidents": "Official MoRTH 2024 state-wise road accident, fatality, collision, and violation statistics.",
    }
    for col, (key, info) in zip(cols, settings.DATASETS.items()):
        found = files(key)
        badge = '<span class="uf-pill uf-pill-ok">Ready</span>' if found else '<span class="uf-pill uf-pill-warn">Missing</span>'
        file_list = ", ".join(p.name for p in found[:3]) + ("…" if len(found) > 3 else "") if found else "No files found"
        with col:
            st.markdown(
                f"""
                <div class="uf-card">
                    {badge}
                    <div class="uf-card-title">{info['title']}</div>
                    <div class="uf-card-meta">
                        {descriptions[key]}<br/><br/>
                        <strong>Files ({len(found)}):</strong> {file_list}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    locs = cached_sensor_locations(str(settings.RAW_DIR / "metr_la"))
    metr_files = files("metr_la")
    if locs is not None and metr_files:
        section_title("METR-LA Corridor Sensor Topology (Los Angeles)")
        try:
            wide, _ = cached_metr(str(metr_files[0]), stamp(metr_files[0]), settings.ZERO_SPEED_IS_MISSING)
            ranked = traffic.sensor_stats(wide)
            st.caption(
                f"Showing {len(locs)} mapped highway sensors from `{metr_files[0].name}` · "
                "Green ≥ 50 mph · Amber 30–50 mph · Red < 30 mph"
            )
            st.pydeck_chart(viz.sensor_map_deck(locs, ranked, settings.LOW_SPEED_THRESHOLD), width="stretch")
        except Exception:
            st.pydeck_chart(viz.sensor_map_deck(locs), width="stretch")

    section_title("Methodological Scope & Data Governance")
    gov_cols = st.columns(2)
    half = (len(settings.LIMITATIONS) + 1) // 2
    for col, items in zip(gov_cols, [settings.LIMITATIONS[:half], settings.LIMITATIONS[half:]]):
        with col:
            st.markdown(
                '<div class="uf-card"><div class="uf-card-meta">'
                + "".join(f"• {item}<br/>" for item in items)
                + "</div></div>",
                unsafe_allow_html=True,
            )


def page_explorer():
    key = st.sidebar.selectbox(
        "Dataset Source",
        list(settings.DATASETS),
        format_func=lambda k: settings.DATASETS[k]["title"],
    )
    all_files = loaders.discover(settings.RAW_DIR / key)
    if not all_files:
        return empty_state(key)
    path = st.sidebar.selectbox("Inspect file", all_files, format_func=lambda p: p.name)

    dict_items = settings.DATA_DICTIONARY[key]
    with st.expander("Dataset Dictionary & Governance Metadata", expanded=False):
        dcols = st.columns(2)
        for idx, (k, v) in enumerate(dict_items.items()):
            dcols[idx % 2].markdown(f"**{k}:** {v}")

    try:
        nrows = 5000 if path.suffix.lower() == ".parquet" and path.stat().st_size > 20_000_000 else None
        frame = cached_raw(str(path), stamp(path)) if nrows is None else loaders.read_table(path, nrows=nrows)
    except loaders.DataLoadError as exc:
        return st.error(str(exc))

    info = validation.profile(frame, path.name, settings.DATASETS[key]["source"])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows Loaded", f"{info['rows']:,}")
    k2.metric("Columns", f"{info['columns']:,}")
    k3.metric("Missing Cells", f"{info['missing_values']:,}")
    k4.metric("Duplicate Rows", f"{int(frame.duplicated().sum()):,}")
    source_line(path.name, info["date_range"] or "no date column detected")

    tab_preview, tab_schema = st.tabs(["Sample Records", "Column Schema Audit"])
    with tab_preview:
        st.dataframe(frame.head(100).iloc[:, :40], width="stretch", height=380)
    with tab_schema:
        table = validation.column_table(frame)
        st.dataframe(table, hide_index=True, width="stretch", height=380)
        download(table, f"{path.stem}_columns.csv", "Export Schema CSV")


def page_traffic():
    loaded = metr_selection()
    if not loaded:
        return
    wide, _, _ = loaded
    unit = settings.METR_SPEED_UNIT
    stats = traffic.overall_stats(wide)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"Mean Speed ({unit})", f"{stats['mean']:.1f}")
    k2.metric(f"Median Speed ({unit})", f"{stats['median']:.1f}")
    k3.metric(f"5th Percentile ({unit})", f"{stats['p5']:.1f}")
    k4.metric("Active Sensors", f"{wide.shape[1]:,}")
    k5.metric("Valid Readings", f"{stats['readings']:,}")
    st.caption("Measured spot speed telemetry. Speed is not traffic volume or vehicle count.")

    tab_temporal, tab_spatial = st.tabs(["Temporal Telemetry", "Spatial Map & Sensor Leaderboard"])

    with tab_temporal:
        c1, c2 = st.columns(2)
        values = wide.to_numpy().ravel()
        with c1:
            show_chart(
                viz.histogram_chart(
                    values[~pd.isna(values)],
                    "Speed Distribution",
                    f"Speed ({unit})",
                    threshold=settings.LOW_SPEED_THRESHOLD,
                )
            )
        with c2:
            daily = traffic.network_series(wide).resample("D").mean()
            show_chart(viz.line_chart(daily, "Daily Network Mean Speed", "Date", f"Speed ({unit})", area=True))

        c3, c4 = st.columns(2)
        with c3:
            hourly = traffic.period_stats(wide, "hour")
            show_chart(
                viz.line_chart(
                    hourly.set_index("hour")["mean"],
                    "Diurnal Speed Profile (Hour of Day)",
                    "Hour of Day",
                    f"Mean Speed ({unit})",
                    area=True,
                )
            )
        with c4:
            show_chart(
                viz.heatmap_chart(
                    traffic.weekday_hour_matrix(wide),
                    "Weekday × Hour Speed Matrix",
                    "Hour of Day",
                    "Day of Week",
                    f"Mean ({unit})",
                )
            )

    with tab_spatial:
        ranked = traffic.sensor_stats(wide)
        locs = cached_sensor_locations(str(settings.RAW_DIR / "metr_la"))
        if locs is not None:
            section_title("Sensor Speed Map (Slowest Bottlenecks in Red)")
            st.pydeck_chart(viz.sensor_map_deck(locs, ranked, settings.LOW_SPEED_THRESHOLD), width="stretch")

        section_title("Sensor Performance Leaderboard (Slowest First)")
        st.dataframe(
            ranked,
            hide_index=True,
            width="stretch",
            column_config={
                "sensor_id": st.column_config.TextColumn("Node / Sensor"),
                "mean": st.column_config.NumberColumn(f"Mean ({unit})", format="%.2f"),
                "median": st.column_config.NumberColumn(f"Median ({unit})", format="%.2f"),
                "min": st.column_config.NumberColumn(f"Min ({unit})", format="%.2f"),
                "max": st.column_config.NumberColumn(f"Max ({unit})", format="%.2f"),
                "readings": st.column_config.NumberColumn("Readings", format="%d"),
                "missing_pct": st.column_config.ProgressColumn("Missing %", format="%.1f%%", min_value=0, max_value=100),
            },
        )
        b1, b2 = st.columns(2)
        with b1:
            download(ranked, "sensor_statistics.csv", "Export Sensor Leaderboard CSV")
        with b2:
            download(wide.reset_index(), "filtered_speeds.csv", "Export Filtered Readings CSV")

        compare = st.multiselect(
            "Compare hourly speed profiles across sensors",
            list(wide.columns),
            list(ranked["sensor_id"].head(3)),
        )
        if compare:
            hourly_sensors = wide[compare].groupby(wide.index.hour).mean()
            hourly_sensors.index.name = "hour"
            show_chart(
                viz.line_chart(
                    hourly_sensors,
                    "Selected Sensor Hourly Comparison",
                    "Hour of Day",
                    f"Mean Speed ({unit})",
                )
            )


def page_congestion():
    tab_metr, tab_tomtom = st.tabs(["METR-LA Low-Speed Proxy", "TomTom Congestion Index"])

    with tab_metr:
        loaded = metr_selection()
        if loaded:
            wide, unit, threshold = loaded[0], settings.METR_SPEED_UNIT, threshold_control()
            by_hour = congestion.low_speed_share(wide, threshold, "hour")
            by_day = congestion.low_speed_share(wide, threshold, "dayofweek")
            by_sensor = congestion.low_speed_share(wide, threshold, "sensor").dropna()
            summary = congestion.rush_and_weekend_summary(wide, threshold, settings.RUSH_HOURS)

            overall_share = float((wide.to_numpy(dtype=float)[~pd.isna(wide.to_numpy(dtype=float))] < threshold).mean() * 100)
            peak_hr = int(by_hour.idxmax())
            peak_day = str(by_day.idxmax())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Overall Low-Speed Share", f"{overall_share:.1f}%")
            k2.metric("Peak Congestion Hour", f"{peak_hr:02d}:00", f"{by_hour.max():.1f}% share")
            k3.metric("Most Congested Day", peak_day, f"{by_day.max():.1f}% share")
            k4.metric("Proxy Threshold", f"< {threshold:g} {unit}")
            st.caption(f"Project-defined proxy: share of readings below {threshold:g} {unit} (not an official congestion index).")

            c1, c2 = st.columns(2)
            with c1:
                show_chart(
                    viz.bar_chart(
                        [f"{int(h):02d}:00" for h in by_hour.index],
                        by_hour.values,
                        "Low-Speed Share by Hour",
                        "Hour of Day",
                        "Share (%)",
                        color="#F59E0B",
                    )
                )
            with c2:
                show_chart(
                    viz.bar_chart(
                        by_day.index,
                        by_day.values,
                        "Low-Speed Share by Weekday",
                        "Day of Week",
                        "Share (%)",
                        color="#FB7185",
                    )
                )

            c3, c4 = st.columns(2)
            with c3:
                show_chart(
                    viz.histogram_chart(
                        by_sensor,
                        "Sensor Congestion Exposure Distribution",
                        "Low-Speed Share (%)",
                        bins=24,
                    )
                )
            with c4:
                section_title(f"Rush-Hour vs Off-Peak Summary ({settings.RUSH_HOURS})")
                st.dataframe(
                    summary,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "mean_speed": st.column_config.NumberColumn(f"Mean ({unit})", format="%.2f"),
                        "low_speed_share_pct": st.column_config.ProgressColumn(
                            "Low-Speed Share", format="%.1f%%", min_value=0, max_value=100
                        ),
                        "readings": st.column_config.NumberColumn("Readings", format="%d"),
                    },
                )

            section_title("Top 20 Most Affected Timestamps")
            top = congestion.top_periods(wide, threshold, 20)
            st.dataframe(
                top,
                hide_index=True,
                width="stretch",
                column_config={
                    "low_speed_share_pct": st.column_config.ProgressColumn(
                        "Congested Sensors %", format="%.1f%%", min_value=0, max_value=100
                    )
                },
            )
            download(top, "top_low_speed_periods.csv", "Export Top Affected Timestamps CSV")

    with tab_tomtom:
        table = tomtom_table()
        if table is not None and {"congestion_level", "timestamp"} <= set(table.columns):
            regions = sorted(table["city"].unique())
            selected_regions = st.multiselect("Regions / Counties", regions, regions, key="cong_tomtom_regions")
            filtered = table[table["city"].isin(selected_regions)]
            if filtered.empty:
                st.warning("Select at least one region.")
            else:
                by_city = filtered.groupby("city")["congestion_level"].mean().sort_values(ascending=False)
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Regions Active", f"{len(selected_regions)}")
                k2.metric("Highest Avg Congestion", by_city.index[0], f"{by_city.iloc[0]:.1f}%")
                k3.metric("Lowest Avg Congestion", by_city.index[-1], f"{by_city.iloc[-1]:.1f}%")
                k4.metric("Records Analyzed", f"{len(filtered):,}")

                profile = city_comparison.hourly_profile(filtered, "congestion_level")
                show_chart(
                    viz.line_chart(
                        profile,
                        "TomTom Mean Congestion Level by Hour of Day",
                        "Hour of Day",
                        "Congestion Level (%)",
                        height=350,
                    )
                )
                section_title("Weekday vs Weekend Congestion Comparison")
                wk = city_comparison.weekday_weekend(filtered, "congestion_level")
                st.dataframe(
                    wk,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Weekday": st.column_config.NumberColumn("Weekday (%)", format="%.1f%%"),
                        "Weekend": st.column_config.NumberColumn("Weekend (%)", format="%.1f%%"),
                    },
                )
        elif table is not None:
            st.info("The TomTom files do not contain recognized congestion level timestamps.")


def page_forecast():
    loaded = metr_selection()
    if not loaded:
        return
    wide, unit = loaded[0], settings.METR_SPEED_UNIT

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        target = st.selectbox("Target Series", ["Mean of selected sensors", *wide.columns])
    with c2:
        horizon = st.slider("Horizon (steps ahead)", 1, 24, 1)
    with c3:
        window = st.slider("Moving-Avg Window", 2, 48, settings.MOVING_AVERAGE_WINDOW)

    series = traffic.network_series(wide) if target == "Mean of selected sensors" else wide[target]
    try:
        scores, preds = forecasting.evaluate(
            series, horizon, window, settings.TEST_FRACTION, min_points=settings.MIN_FORECAST_POINTS
        )
    except forecasting.ForecastError as exc:
        return st.warning(str(exc))

    best = scores.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Top Baseline Model", str(best["method"]).replace("_", " ").title())
    k2.metric(f"Best MAE ({unit})", f"{best['MAE']:.2f}")
    k3.metric(f"Best RMSE ({unit})", f"{best['RMSE']:.2f}")
    k4.metric("Holdout Test Points", f"{int(best['test_points']):,}")

    st.caption(
        f"Chronological evaluation on the final {int(settings.TEST_FRACTION * 100)}% of the timeline. "
        "Statistical baselines only — seasonal naive repeats the reading from 7 days prior."
    )

    tab_chart, tab_scores = st.tabs(["Forecast Trajectory", "Baseline Scorecard & Residuals"])
    with tab_chart:
        show_chart(
            viz.line_chart(
                preds.head(576),
                f"Actual vs Baseline Forecasts — {target} (First 576 Test Steps)",
                "Timestamp",
                f"Speed ({unit})",
                height=370,
            )
        )
        download(preds.reset_index(), "forecast_test_predictions.csv", "Export Test Predictions CSV")

    with tab_scores:
        st.dataframe(
            scores,
            hide_index=True,
            width="stretch",
            column_config={
                "MAE": st.column_config.NumberColumn(f"MAE ({unit})", format="%.3f"),
                "RMSE": st.column_config.NumberColumn(f"RMSE ({unit})", format="%.3f"),
                "test_points": st.column_config.NumberColumn("Test Points", format="%d"),
            },
        )
        best_col = str(best["method"])
        residuals = (preds[best_col] - preds["actual"]).dropna()
        show_chart(
            viz.histogram_chart(
                residuals,
                f"Forecast Error Distribution ({best_col.replace('_', ' ').title()}: Predicted − Actual)",
                f"Error ({unit})",
                bins=35,
                threshold=0.0,
            )
        )


def page_accidents():
    loaded = accident_selection()
    if not loaded:
        return
    path, table, labels, values = loaded
    source_line(path.name)
    st.caption("Official aggregated MoRTH 2024 reporting — no coordinates, timestamps, or street-level hotspots.")

    c1, c2, c3 = st.columns(3)
    with c1:
        label = st.selectbox("Group By Dimension", labels)
    year_col = next((c for c in values if str(c).strip().lower() == "year"), None)
    if year_col is not None:
        with c2:
            year = st.selectbox("Reporting Year", sorted(table[year_col].dropna().unique(), reverse=True))
        table = table[table[year_col] == year]
        values = [c for c in values if c != year_col]
    with c2 if year_col is None else c3:
        value = st.selectbox("Primary Metric", values)

    body, totals = accidents.split_totals(table, label)
    if year_col is None:
        with c3:
            states = st.multiselect("Filter Categories (empty = all)", sorted(body[label].dropna().astype(str).unique()))
    else:
        states = st.multiselect("Filter Categories (empty = all)", sorted(body[label].dropna().astype(str).unique()))

    if states:
        body = body[body[label].astype(str).isin(states)]
    ranked = accidents.ranking(body, label, value)
    if ranked.empty:
        return st.warning("No numeric values for this selection.")

    total_shown = float(ranked[value].sum())
    leader_name = str(ranked[label].iloc[0])
    leader_val = float(ranked[value].iloc[0])
    leader_share = (leader_val / total_shown * 100) if total_shown else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Sum ({value})", f"{total_shown:,.0f}")
    k2.metric("Highest Category", leader_name, f"{leader_val:,.0f}")
    k3.metric("Leader Share", f"{leader_share:.1f}%")
    k4.metric("Categories Ranked", f"{len(ranked):,}")
    st.caption(f"Do not sum rate/percentage columns. {len(totals)} summary/share row(s) excluded automatically.")

    tab_rank, tab_yoy, tab_trend, tab_ratio = st.tabs(
        ["Rankings", "Year-over-Year Delta", "Multi-Year Trend", "Severity Ratio (per 100)"]
    )
    top = ranked.head(15)

    with tab_rank:
        show_chart(
            viz.bar_chart(
                top[label],
                top[value],
                f"Top {len(top)} — {value}",
                value,
                label,
                horizontal=True,
                color="#38BDF8",
            )
        )
        st.dataframe(
            ranked,
            hide_index=True,
            width="stretch",
            column_config={
                value: st.column_config.ProgressColumn(
                    value, format="%,.1f", min_value=0, max_value=float(ranked[value].max() or 1)
                )
            },
        )
        download(ranked, f"{path.stem}_ranking.csv", "Export Ranking CSV")

    dated = {c: accidents.year_of(c) for c in values if accidents.year_of(c)}
    with tab_yoy:
        if len(dated) >= 2:
            ordered = sorted(dated, key=dated.get)
            yc1, yc2 = st.columns(2)
            with yc1:
                earlier = st.selectbox("Earlier year column", ordered, index=len(ordered) - 2)
            with yc2:
                later = st.selectbox("Later year column", ordered, index=len(ordered) - 1)
            if dated[earlier] < dated[later]:
                yoy = accidents.yoy_change(body, label, earlier, later)
                show_chart(
                    viz.bar_chart(
                        yoy[label].head(18),
                        yoy["change_pct"].head(18),
                        f"YoY % Change ({earlier} → {later})",
                        "Change (%)",
                        label,
                        horizontal=True,
                        diverging=True,
                    )
                )
                st.dataframe(yoy, hide_index=True, width="stretch")
            else:
                st.info("Choose an earlier year and a later year.")
        else:
            st.info("At least two year-tagged numeric columns are required for YoY comparison.")

    with tab_trend:
        if len(dated) >= 2:
            columns = st.multiselect(
                "Select year columns measuring the same metric",
                sorted(dated, key=dated.get),
                default=sorted(dated, key=dated.get),
            )
            years = [dated[c] for c in columns]
            if len(columns) >= 2 and len(set(years)) == len(years):
                trend = accidents.trend_table(body, label, sorted(columns, key=dated.get), top[label].head(5))
                show_chart(
                    viz.line_chart(
                        trend,
                        "Multi-Year Trajectory (Top 5 Categories)",
                        "Year",
                        "Reported Value",
                    )
                )
            elif columns:
                st.info("Choose at least two columns with distinct years.")
        else:
            st.info("Multi-year trend requires at least two year-tagged columns.")

    with tab_ratio:
        st.caption("per_100 = numerator / denominator × 100. Only combine compatible same-year definitions.")
        rc1, rc2 = st.columns(2)
        with rc1:
            num = st.selectbox("Numerator", [None, *values])
        with rc2:
            den = st.selectbox("Denominator", [None, *values])
        if num and den and num != den:
            try:
                rt = accidents.ratio_table(body, label, num, den)
                show_chart(
                    viz.bar_chart(
                        rt[label].head(15),
                        rt["per_100"].head(15),
                        f"Top 15: {num} per 100 {den}",
                        "Per 100",
                        label,
                        horizontal=True,
                        color="#FB7185",
                    )
                )
                st.dataframe(rt, hide_index=True, width="stretch")
            except ValueError as exc:
                st.warning(str(exc))


def page_cities():
    table = tomtom_table()
    if table is None:
        return
    st.sidebar.markdown("---")
    st.sidebar.markdown("**TomTom Region Filters**")
    all_cities = sorted(table["city"].unique())
    cities = st.sidebar.multiselect("Regions / Counties", all_cities, all_cities)
    table = table[table["city"].isin(cities)]
    if table.empty:
        return st.warning("Select at least one region.")
    try:
        common = city_comparison.common_period(table)
    except ValueError as exc:
        return st.warning(str(exc))

    summary = city_comparison.city_summary(common)
    st.caption(
        f"Aligned Common Period: `{common['timestamp'].min()}` to `{common['timestamp'].max()}` · "
        "TomTom regional aggregates (independent from METR-LA)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Regions Compared", f"{len(summary)}")
    if "speed" in summary and summary["speed"].notna().any():
        fastest = summary.loc[summary["speed"].idxmax()]
        k2.metric("Fastest Avg Speed", fastest["city"], f"{fastest['speed']:.1f} km/h")
    if "congestion_level" in summary and summary["congestion_level"].notna().any():
        most_cong = summary.loc[summary["congestion_level"].idxmax()]
        k3.metric("Highest Congestion", most_cong["city"], f"{most_cong['congestion_level']:.1f}%")
    if "travel_time_per_10km" in summary and summary["travel_time_per_10km"].notna().any():
        slowest_tt = summary.loc[summary["travel_time_per_10km"].idxmax()]
        k4.metric("Slowest 10km Time", slowest_tt["city"], f"{slowest_tt['travel_time_per_10km']:.1f} min")

    env = viz.scatter_city_chart(summary)
    if env is not None:
        show_chart(env)

    units = {
        "speed": ("km/h", "#38BDF8"),
        "free_flow_speed": ("km/h", "#10B981"),
        "congestion_level": ("%", "#F59E0B"),
        "travel_time_per_10km": ("minutes", "#A78BFA"),
    }
    present = [(name, *units[name]) for name in units if name in summary and summary[name].notna().any()]
    for idx in range(0, len(present), 2):
        row_cols = st.columns(2)
        for col, (name, unit, color) in zip(row_cols, present[idx : idx + 2]):
            data = summary.dropna(subset=[name]).sort_values(name, ascending=False)
            with col:
                show_chart(
                    viz.bar_chart(
                        data["city"],
                        data[name],
                        f"Mean {name.replace('_', ' ').title()}",
                        "Region",
                        unit,
                        color=color,
                    )
                )

    section_title("Regional Performance Summary")
    st.dataframe(summary, hide_index=True, width="stretch")
    download(common, "tomtom_filtered.csv", "Export Filtered TomTom Data CSV")


def page_reports():
    findings, sheets, quality = [], {}, []

    loaded = metr_selection()
    if loaded:
        wide, summary, path = loaded
        threshold = threshold_control()
        findings += reports.traffic_findings(wide, threshold, settings.METR_SPEED_UNIT)
        sheets["sensor_stats"] = traffic.sensor_stats(wide)
        quality += [{"dataset": path.name, "check": k, "value": v} for k, v in summary.items()]
        try:
            scores, _ = forecasting.evaluate(
                traffic.network_series(wide),
                window=settings.MOVING_AVERAGE_WINDOW,
                min_points=settings.MIN_FORECAST_POINTS,
            )
            sheets["forecast_scores"] = scores
            findings += [
                f"Forecast (1 step, network mean): {r.method} MAE {r.MAE:.2f}, RMSE {r.RMSE:.2f}."
                for r in scores.itertuples()
            ]
        except forecasting.ForecastError as exc:
            findings.append(f"Forecast skipped: {exc}")

    table = tomtom_table()
    if table is not None:
        try:
            summary = city_comparison.city_summary(city_comparison.common_period(table))
            findings += reports.city_findings(summary)
            sheets["city_summary"] = summary
        except ValueError as exc:
            findings.append(f"TomTom comparison skipped: {exc}")

    accident = accident_selection()
    if accident:
        path, data, labels, values = accident
        value = st.selectbox("Accident metric included in report", values)
        ranked = accidents.ranking(data, labels[0], value)
        findings += reports.accident_findings(ranked, labels[0], value, path.name)
        sheets["accident_ranking"] = ranked
        _, info = pipeline.load_accident_table(path)
        quality += [{"dataset": path.name, "check": k, "value": v} for k, v in info.items()]

    if not findings:
        return st.info("No findings yet: add at least one dataset.")

    k1, k2, k3 = st.columns(3)
    k1.metric("Generated Findings", f"{len(findings)}")
    k2.metric("Audit Checks Logged", f"{len(quality)}")
    k3.metric("Excel Sheets Ready", f"{len(sheets) + 1}")

    tab_findings, tab_quality = st.tabs(["Executive Findings", "Data Quality Audit"])
    report = reports.report_frame(findings)
    qdf = pd.DataFrame(quality) if quality else None
    if qdf is not None:
        sheets["data_quality"] = qdf

    with tab_findings:
        for finding in findings:
            st.markdown(f"- {finding}")
        st.caption("Historical patterns and baseline forecasts are estimates, not guaranteed predictions.")
        b1, b2 = st.columns(2)
        with b1:
            download(report, "urbanflow_findings.csv", "Export Findings (CSV)")
        with b2:
            st.download_button(
                "Export Full Workbook (Excel)",
                reports.to_excel_bytes({"findings": report, **sheets}),
                "urbanflow_report.xlsx",
            )

    with tab_quality:
        if qdf is not None:
            st.dataframe(qdf, hide_index=True, width="stretch")
            download(qdf, "data_quality.csv", "Export Quality Audit CSV")
        else:
            st.info("No quality audit checks recorded.")


# ---------------------------------------------------------------------------
# Navigation & Shell
# ---------------------------------------------------------------------------

PAGES = {
    "Overview": ("🏠", "Executive Command Center", page_overview),
    "Dataset Explorer": ("🗂️", "Raw Schema & Record Inspector", page_explorer),
    "Traffic & Sensor Analysis": ("📡", "METR-LA Corridor Speed Telemetry", page_traffic),
    "Congestion Analysis": ("🚦", "Bottlenecks & Urban Congestion Index", page_congestion),
    "Traffic Forecasting": ("📈", "Chronological Baseline Studio", page_forecast),
    "India Accident Intelligence": ("🛡️", "MoRTH 2024 Road Safety Analytics", page_accidents),
    "City Comparison": ("🌆", "TomTom Cross-Region Benchmarking", page_cities),
    "Reports & Data Quality": ("📋", "Audit Trail & Report Exports", page_reports),
}

with st.sidebar:
    st.markdown(
        """
        <div class="uf-brand">
            <div class="uf-brand-title">URBANFLOW</div>
            <div class="uf-brand-sub">Mobility Intelligence Suite</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    choice = st.radio(
        "Navigation",
        list(PAGES),
        format_func=lambda name: f"{PAGES[name][0]}  {name}",
        label_visibility="collapsed",
    )

_, subtitle, handler = PAGES[choice]
st.markdown(
    f"""
    <div class="uf-header">
        <div>
            <h1>{choice}</h1>
            <p>{subtitle} · {NOTE}</p>
        </div>
        <span class="uf-pill">Historical Telemetry</span>
    </div>
    """,
    unsafe_allow_html=True,
)
handler()
