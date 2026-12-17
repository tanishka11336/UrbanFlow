"""Interactive Vega-Lite (Altair) and PyDeck visualizations for the UrbanFlow dashboard."""
import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk

PALETTE = ["#38BDF8", "#10B981", "#F59E0B", "#A78BFA", "#FB7185", "#2DD4BF", "#F97316"]
GRID_COLOR = "#1E293B"
LABEL_COLOR = "#94A3B8"
TITLE_COLOR = "#F8FAFC"


def _style(chart: alt.Chart, title: str = "", height: int = 320) -> alt.Chart:
    """Apply consistent dark enterprise telemetry styling to an Altair chart."""
    styled = chart.properties(height=height)
    if title:
        styled = styled.properties(title=alt.TitleParams(text=title, color=TITLE_COLOR, fontSize=14, anchor="start"))
    return (
        styled.configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(
            gridColor=GRID_COLOR,
            domainColor=GRID_COLOR,
            tickColor=GRID_COLOR,
            labelColor=LABEL_COLOR,
            titleColor=LABEL_COLOR,
            labelFontSize=11,
            titleFontSize=11,
        )
        .configure_legend(
            labelColor=LABEL_COLOR,
            titleColor=TITLE_COLOR,
            orient="top",
            direction="horizontal",
        )
    )


def line_chart(
    data: pd.Series | pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    area: bool = False,
    height: int = 320,
) -> alt.Chart:
    """Interactive single- or multi-series line/area chart with tooltips."""
    frame = data.to_frame(name=ylabel) if isinstance(data, pd.Series) else data.copy()
    index_name = frame.index.name or "index"
    is_time = pd.api.types.is_datetime64_any_dtype(frame.index)
    df = frame.reset_index().rename(columns={frame.index.name or "index": "x"})
    melted = df.melt(id_vars="x", var_name="series", value_name="value").dropna(subset=["value"])

    x_type = "T" if is_time else ("Q" if pd.api.types.is_numeric_dtype(df["x"]) else "O")
    x_enc = alt.X(f"x:{x_type}", title=xlabel)
    y_enc = alt.Y("value:Q", title=ylabel, scale=alt.Scale(zero=False))
    tooltip = [
        alt.Tooltip(f"x:{x_type}", title=xlabel),
        alt.Tooltip("series:N", title="Series"),
        alt.Tooltip("value:Q", title=ylabel, format=",.2f"),
    ]

    if area and len(frame.columns) == 1:
        base = alt.Chart(melted).encode(x=x_enc, y=y_enc, tooltip=tooltip)
        chart = (
            base.mark_area(
                line={"color": PALETTE[0], "strokeWidth": 2},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(56, 189, 248, 0.35)", offset=0),
                        alt.GradientStop(color="rgba(56, 189, 248, 0.02)", offset=1),
                    ],
                    x1=1, x2=1, y1=1, y2=0,
                ),
            )
            + base.mark_circle(size=24, color=PALETTE[0], opacity=0.0).encode(opacity=alt.value(0))
        )
    else:
        color_enc = (
            alt.Color("series:N", title="", scale=alt.Scale(range=PALETTE))
            if len(frame.columns) > 1
            else alt.value(PALETTE[0])
        )
        chart = (
            alt.Chart(melted)
            .mark_line(strokeWidth=2.2, point=alt.OverlayMarkDef(size=28, opacity=0.65))
            .encode(x=x_enc, y=y_enc, color=color_enc, tooltip=tooltip)
        )
    return _style(chart, title=title, height=height).interactive()


def bar_chart(
    labels,
    values,
    title: str,
    xlabel: str,
    ylabel: str,
    horizontal: bool = False,
    color: str = PALETTE[0],
    diverging: bool = False,
    height: int = 320,
) -> alt.Chart:
    """Interactive bar chart supporting vertical, horizontal, and diverging positive/negative modes."""
    df = pd.DataFrame({"label": [str(x) for x in labels], "value": pd.to_numeric(values, errors="coerce")}).dropna()
    if horizontal:
        height = max(height, min(620, 26 * len(df) + 50))
        y_enc = alt.Y("label:N", sort="-x", title=ylabel)
        x_enc = alt.X("value:Q", title=xlabel)
        mark = alt.Chart(df).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
    else:
        x_enc = alt.X("label:N", sort=None, title=xlabel, axis=alt.Axis(labelAngle=-30 if len(df) > 8 else 0))
        y_enc = alt.Y("value:Q", title=ylabel)
        mark = alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)

    if diverging:
        color_enc = alt.condition(alt.datum.value >= 0, alt.value("#EF4444"), alt.value("#10B981"))
    else:
        color_enc = alt.value(color)

    chart = mark.encode(
        x=x_enc,
        y=y_enc,
        color=color_enc,
        tooltip=[
            alt.Tooltip("label:N", title=ylabel if horizontal else xlabel),
            alt.Tooltip("value:Q", title=xlabel if horizontal else ylabel, format=",.2f"),
        ],
    )
    return _style(chart, title=title, height=height)


def histogram_chart(
    values,
    title: str,
    xlabel: str,
    bins: int = 36,
    threshold: float | None = None,
    height: int = 320,
) -> alt.Chart:
    """Interactive binned histogram with optional threshold rule line."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    counts, edges = np.histogram(arr, bins=bins)
    df = pd.DataFrame({
        "bin_start": edges[:-1],
        "bin_end": edges[1:],
        "count": counts,
    })
    bars = (
        alt.Chart(df)
        .mark_bar(color=PALETTE[0], cornerRadiusTopLeft=2, cornerRadiusTopRight=2, opacity=0.88)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=xlabel),
            x2="bin_end:Q",
            y=alt.Y("count:Q", title="Readings"),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="From", format=".1f"),
                alt.Tooltip("bin_end:Q", title="To", format=".1f"),
                alt.Tooltip("count:Q", title="Readings", format=","),
            ],
        )
    )
    if threshold is not None:
        rule_df = pd.DataFrame({"threshold": [threshold]})
        rule = (
            alt.Chart(rule_df)
            .mark_rule(color="#F59E0B", strokeDash=[5, 4], strokeWidth=2)
            .encode(x="threshold:Q", tooltip=[alt.Tooltip("threshold:Q", title="Low-speed threshold", format=".1f")])
        )
        chart = bars + rule
    else:
        chart = bars
    return _style(chart, title=title, height=height)


def heatmap_chart(
    matrix: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    value_label: str,
    height: int = 310,
) -> alt.Chart:
    """Interactive Weekday x Hour speed/congestion heatmap."""
    df = matrix.copy()
    df.index.name = "row"
    melted = df.reset_index().melt(id_vars="row", var_name="col", value_name="val").dropna(subset=["val"])
    row_order = [str(x) for x in matrix.index]
    col_order = [str(x) for x in matrix.columns]
    melted["row"] = melted["row"].astype(str)
    melted["col"] = melted["col"].astype(str)

    chart = (
        alt.Chart(melted)
        .mark_rect(cornerRadius=3, stroke="#0B1120", strokeWidth=1.5)
        .encode(
            x=alt.X("col:O", sort=col_order, title=xlabel),
            y=alt.Y("row:O", sort=row_order, title=ylabel),
            color=alt.Color("val:Q", title=value_label, scale=alt.Scale(scheme="viridis")),
            tooltip=[
                alt.Tooltip("row:N", title=ylabel),
                alt.Tooltip("col:N", title=xlabel),
                alt.Tooltip("val:Q", title=value_label, format=".2f"),
            ],
        )
    )
    return _style(chart, title=title, height=height)


def scatter_city_chart(summary: pd.DataFrame, height: int = 340) -> alt.Chart | None:
    """Speed vs Congestion Level scatter comparison across TomTom cities/counties."""
    if not {"speed", "congestion_level", "city"} <= set(summary.columns):
        return None
    df = summary.dropna(subset=["speed", "congestion_level"]).copy()
    if df.empty:
        return None
    size_enc = (
        alt.Size("travel_time_per_10km:Q", title="Travel time / 10km (min)", scale=alt.Scale(range=[140, 650]))
        if "travel_time_per_10km" in df and df["travel_time_per_10km"].notna().any()
        else alt.value(260)
    )
    chart = (
        alt.Chart(df)
        .mark_circle(opacity=0.9, stroke="#0B1120", strokeWidth=1.5)
        .encode(
            x=alt.X("speed:Q", title="Mean Speed (km/h)", scale=alt.Scale(zero=False)),
            y=alt.Y("congestion_level:Q", title="Mean Congestion Level (%)", scale=alt.Scale(zero=False)),
            size=size_enc,
            color=alt.Color("city:N", title="Region", scale=alt.Scale(range=PALETTE)),
            tooltip=[
                alt.Tooltip("city:N", title="Region"),
                alt.Tooltip("speed:Q", title="Mean Speed (km/h)", format=".1f"),
                alt.Tooltip("congestion_level:Q", title="Congestion (%)", format=".1f"),
            ],
        )
    )
    return _style(chart, title="Speed vs Congestion Operating Envelope", height=height)


def sensor_map_deck(
    locations: pd.DataFrame,
    sensor_stats: pd.DataFrame | None = None,
    low_speed_threshold: float = 30.0,
) -> pdk.Deck:
    """Build a PyDeck ScatterplotLayer map of METR-LA sensors colored by mean speed."""
    df = locations.copy()
    if sensor_stats is not None and not sensor_stats.empty:
        stats = sensor_stats.copy()
        stats["sensor_id"] = stats["sensor_id"].astype(str)
        merged = df.merge(stats, left_on="node_id", right_on="sensor_id", how="inner")
        if merged.empty:
            merged = df.merge(stats, left_on="real_sensor_id", right_on="sensor_id", how="inner")
        df = merged if not merged.empty else df

    if "mean" in df.columns:
        def _rgb(speed: float) -> list[int]:
            if pd.isna(speed):
                return [148, 163, 184, 180]
            if speed < low_speed_threshold:
                return [239, 68, 68, 220]      # Crimson: bottleneck
            if speed < 50.0:
                return [245, 158, 11, 220]     # Amber: moderate flow
            return [16, 185, 129, 220]         # Emerald: free flow

        df["color"] = df["mean"].apply(_rgb)
        df["mean_fmt"] = df["mean"].map(lambda v: f"{v:.1f} mph" if pd.notna(v) else "N/A")
        df["missing_fmt"] = df["missing_pct"].map(lambda v: f"{v:.1f}%" if pd.notna(v) else "N/A")
        tooltip_html = (
            "<b>Node:</b> {node_id} (Sensor {real_sensor_id})<br/>"
            "<b>Mean Speed:</b> {mean_fmt}<br/>"
            "<b>Missing:</b> {missing_fmt}"
        )
    else:
        df["color"] = [[56, 189, 248, 210] for _ in range(len(df))]
        tooltip_html = "<b>Node:</b> {node_id}<br/><b>Sensor ID:</b> {real_sensor_id}"

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=df,
        get_position="[longitude, latitude]",
        get_fill_color="color",
        get_radius=320,
        radius_min_pixels=4,
        radius_max_pixels=12,
        pickable=True,
        auto_highlight=True,
    )
    view_state = pdk.ViewState(
        latitude=float(df["latitude"].mean()),
        longitude=float(df["longitude"].mean()),
        zoom=9.8,
        pitch=25,
    )
    return pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        map_style=None,
        tooltip={"html": tooltip_html, "style": {"backgroundColor": "#111827", "color": "#F8FAFC"}},
    )
