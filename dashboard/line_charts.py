"""Training and evaluation line charts."""
from collections import defaultdict
from html import escape

import pandas as pd
import streamlit as st

from dashboard.analysis import condition_key, config_description, interval_points, resource_windows
from dashboard.analysis_plots import AXES, METRICS, ROLE_DASHES, chart_title

HEIGHT = 380
PLOT_LEFT = 64
LEGEND = {"left": PLOT_LEFT, "padding": 0, "itemWidth": 20, "itemHeight": 14, "itemGap": 8}
ZOOM_EMPHASIS = {"iconStyle": {"borderColor": "#4c92d3", "color": "rgba(76,146,211,0.32)"}}


def time_axis(start, end):
    start, end = float(start), float(end)
    return {"type": "value", "min": start, "max": end,
            "axisLabel": {"showMinLabel": round(start, 3) == start, "showMaxLabel": round(end, 3) == end}}


def render_lines(lines, title, key, x, metric, x_label, y_label, x_axis, y_axis, roles=()):
    datasets, series = [], []
    for index, (label, color, dash, tooltip, frame) in enumerate(lines):
        valid = frame[metric].notna()
        single = valid.sum() == 1
        datasets.append({"source": frame})
        series.append({"name": label, "type": "line", "datasetIndex": index,
                       "encode": {"x": x, "y": metric}, "showSymbol": not roles or bool(single),
                       "symbolSize": 6 if single else 2,
                       "triggerLineEvent": True, "emphasis": {"focus": "series"},
                       "blur": {"lineStyle": {"opacity": 0.18}, "itemStyle": {"opacity": 0.18}},
                       "lineStyle": {"width": 2, "color": color, "type": dash}, "itemStyle": {"color": color},
                       "tooltip": {"formatter": tooltip}})
        if roles:
            series[-1]["encode"]["tooltip"] = [metric, *frame.columns[2:]]
            datasets[-1]["dimensions"] = [dict(name=col, displayName=tooltip if col == metric else col)
                                           for col in frame.columns]
            del series[-1]["tooltip"]
            if not single:
                isolated = valid & ~valid.shift(1, fill_value=False) & ~valid.shift(-1, fill_value=False)
                if isolated.any():
                    series.append({"name": label, "type": "scatter", "data": frame.loc[isolated, [x, metric]].values.tolist(),
                                   "symbolSize": 6, "itemStyle": {"color": color}, "silent": True,
                                   "tooltip": {"show": False}, "emphasis": {"disabled": True}})
    labels = list(dict.fromkeys(line[0] for line in lines))
    role_names = {"root_ps": "Root", "edge_ps": "Edge", "worker": "Worker", "eval": "Evaluator"}
    role_labels = [role_names[role] for role in ROLE_DASHES if role in roles]
    label_width = max(48, 7 * max(map(len, labels + role_labels)))
    footer, row_height = 12, 24
    height = HEIGHT + row_height * ((len(labels) - 1) // 4 + bool(roles))
    legend = {**LEGEND, "textStyle": {"fontSize": 12, "width": label_width, "lineHeight": 14}}
    if roles:
        legend.update(itemWidth=30, itemHeight=3, icon="rect")
    spec = {"title": chart_title(title),
            "legend": legend,
            "dataset": datasets, "series": series,
            "grid": {"left": PLOT_LEFT, "right": 16, "top": 28, "outerBoundsMode": "none"},
            "xAxis": {**x_axis, "name": x_label, "nameLocation": "middle", "nameGap": 28},
            "yAxis": {"type": "value", "name": y_label, "nameLocation": "middle", "nameGap": 43,
                      **y_axis},
            "tooltip": {"trigger": "axis" if roles else "item"}, "dataZoom": [{"type": "inside", "filterMode": "none"}],
            "toolbox": {"feature": {
                "dataZoom": {"xAxisIndex": 0, "yAxisIndex": 0, "filterMode": "none",
                             "title": {"zoom": "Toggle box zoom", "back": "Undo zoom"},
                             "emphasis": ZOOM_EMPHASIS},
                "restore": {}, "saveAsImage": {"type": "svg", "name": title}}}}
    if roles:
        spec["stateAnimation"] = {"duration": 0}
        spec["axisPointer"] = {"animation": False, "triggerEmphasis": False}
        spec["tooltip"]["transitionDuration"] = 0
        # filled segments keep the role pattern visible without a legend marker
        spans = {"root_ps": [(0, 30)], "edge_ps": [(0, 8), (11, 19), (22, 30)],
                 "worker": [(0, 8), (11, 13), (16, 24), (27, 29)],
                 "eval": [(start, start + 2) for start in range(0, 30, 4)]}
        role_key = {}
        for role in ROLE_DASHES:
            if role not in roles:
                continue
            name = role_names[role]
            path = "".join(f"M{left} 0H{right}V2H{left}Z" for left, right in spans[role])
            role_key[name] = {"name": name, "icon": "path://" + path}
            series.append({"name": name, "type": "line", "data": [], "itemStyle": {"color": "#888"}})
        spec["legend"] = [legend, {**legend, "selectedMode": False, "bottom": footer}]
    cell_width = legend["itemWidth"] + 5 + legend["itemGap"] + label_width
    layouts = []
    for columns in range(1, min(4, max(len(labels), len(role_labels))) + 1):
        def wrapped(items):
            result = []
            for i, item in enumerate(items):
                if i and not i % columns:
                    result.append("")
                result.append(item)
            return result
        role_rows = (len(role_labels) + columns - 1) // columns
        rows = (len(labels) + columns - 1) // columns + role_rows
        keys = {"data": wrapped(labels), "bottom": footer + role_rows * row_height}
        if roles:
            keys = [keys, {"data": wrapped(role_key.values())}]
        layouts.append({"query": {"minWidth": PLOT_LEFT + columns * cell_width + 12 if columns > 1 else 0},
                        "option": {"legend": keys, "grid": {"bottom": footer + row_height * rows + 46}}})
    st.echarts_chart({"baseOption": spec, "media": layouts}, renderer="svg", height=height, key=key)


def training_plot(runs, metric, x, interval, colors, time_range, panel_id):
    source, title, scale = METRICS[metric]
    lines, missing = [], []
    for run in runs:
        records = interval_points(run["progress"], interval) if source == "intervals" else run[source]
        columns = [x, metric]
        if source == "evaluations":
            columns.extend(col for col in ("version", "samples", "alignment_error_s") if col != x)
        frame = pd.DataFrame.from_records(records, columns=columns).dropna(subset=[x])
        if not frame[metric].count():
            missing.append(run["display_name"])
            continue
        if scale != 1:
            frame[metric] = frame[metric] * scale
        description = f'{run["config_label"]} — {config_description(run["config"])}'
        tooltip = (f'{escape(description)}<br>{escape(run["name"])}'
                   f'<br>{AXES[x]}: {{@{x}}}<br>{title}: {{@{metric}}}')
        if source == "evaluations":
            tooltip += "<br>Evaluated version: {@version}"
            if x != "samples":
                tooltip += "<br>Applied samples: {@samples}"
            if frame["alignment_error_s"].notna().any():
                tooltip += "<br>Alignment error estimate (s): {@alignment_error_s}"
        color = colors[condition_key(run["config"], run["summary"])]
        lines.append((run["display_name"], color, "solid", tooltip, frame))
    if not lines:
        st.info(f"No matching measurements: {title}")
        return
    if missing:
        st.caption("No matching measurements: " + ", ".join(missing))
    units = {"accuracy": "%", "loss": "Loss", "samples": "Samples", "aggregate": "Contributions/update",
             "result_delay_s": "Seconds", "snapshot_wait_s": "Seconds"}
    axis = time_axis(*time_range) if time_range and x != "samples" else {"type": "value", "scale": True}
    render_lines(lines, title, f"training-{panel_id}-{metric}", x, metric, AXES[x],
                 units.get(metric, "Root updates"), axis, {"scale": True})


def resource_plot(runs, metric, x, nodes, colors, window, time_range, panel_id):
    _, title, scale = METRICS[metric]
    lines, missing, roles = [], [], set()
    for run in runs:
        grouped = defaultdict(list)
        for row in run["resources"]:
            if (run["path"], row["node"]) in nodes and row.get(x) is not None:
                grouped[row["node"]].append(row)
        before = len(lines)
        color = colors[condition_key(run["config"], run["summary"])]
        for device in run["config"]["nodes"]:
            node, role = device["id"], device["role"]
            points = grouped.get(node, [])
            if window:
                points = resource_windows(points, metric, x, window)
            extra = ["display_window_s", "observations"] if window else ["interval_s"]
            frame = pd.DataFrame.from_records(points, columns=[x, metric, *extra, "alignment_error_s"])
            if not frame[metric].count():
                continue
            frame[metric] = frame[metric] * scale
            tooltip = f'{run["name"]} / {node} · {title}'
            if x != "aligned_s" or not frame["alignment_error_s"].notna().any():
                frame = frame.drop(columns="alignment_error_s")
            frame = frame.rename(columns={"interval_s": "Sampling interval (s)", "display_window_s": "Display window (s)",
                                  "observations": "Observations", "alignment_error_s": "Alignment error (s)"})
            lines.append((run["config_label"], color, ROLE_DASHES[role], tooltip, frame))
            roles.add(role)
        if len(lines) == before:
            missing.append(run["display_name"])
    if not lines:
        st.info(f"No matching measurements or devices: {title}")
        return
    if missing:
        st.caption("No matching measurements or devices: " + ", ".join(missing))
    axis = time_axis(*time_range) if time_range and x == "aligned_s" else {"type": "value", "scale": True}
    render_lines(lines, title, f"resource-{panel_id}-{metric}", x, metric, AXES[x],
                 title.split("(")[-1].rstrip(")"), axis, {"scale": True}, roles)
