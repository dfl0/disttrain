"""Plot interval throughput for selected runs."""
from collections import Counter
from html import escape
from math import ceil, floor, log10

import pandas as pd
import streamlit as st

from dashboard.chart_colors import PALETTE
from dashboard.line_charts import LEGEND, PLOT_LEFT, ZOOM_EMPHASIS, chart_title, render_lines, time_axis
from dashboard.analysis import config_description, condition_key, interval_points, policy_label, worker_delays

X = "Root training elapsed (s)"
Y = "Training throughput (samples/s)"
POLICY_COLORS = {"sync / flat": PALETTE[0], "async / flat": PALETTE[1]}


def throughput_plot(runs, interval, colors, time_range, panel_id, view, focus_path=None):
    groups = {}
    missing = []
    for run in runs:
        points = pd.DataFrame(interval_points(run["progress"], interval), columns=["elapsed", "throughput"])
        if points["throughput"].count() == 0:
            missing.append(run["display_name"])
            continue
        workers = sum(n["role"] == "worker" for n in run["config"]["nodes"])
        groups.setdefault(workers if view == "By worker count" else 0, []).append((run, points))
    if missing:
        st.caption("No throughput measurements: " + ", ".join(missing))
    if not groups:
        st.info("No throughput measurements selected.")
        return
    frames = [frame for group in groups.values() for _, frame in group]
    x_range = time_range or [0, max(frame["elapsed"].max() for frame in frames)]
    y_max = max(1, max(frame["throughput"].max() for frame in frames) * 1.05)
    step = 10 ** (floor(log10(y_max)) - 1)
    y_max = ceil(y_max / step) * step
    styles = {}
    conditions = {}
    workloads = set()
    for group in groups.values():
        for run, _ in group:
            config = run["config"]
            workloads.add(config.get("workload"))
            workers = sum(node["role"] == "worker" for node in config["nodes"])
            style = (policy_label(config), workers, tuple(worker_delays(config)))
            styles[run["path"]] = style
            conditions.setdefault(style, set()).add(condition_key(config, run["summary"]))
    repeats = Counter(styles.values())
    delays = {delay for _, _, delay in conditions if delay}
    use_policies = (len(workloads) == 1 and len(delays) <= 1
                    and all(policy in POLICY_COLORS and len(delay) <= 1 and len(keys) == 1
                            for (policy, _, delay), keys in conditions.items()))
    for workers, group in sorted(groups.items()):
        title = f"Training throughput · {workers} workers" if workers else "Training throughput"
        lines = []
        for run, frame in group:
            if focus_path is not None and run["path"] != focus_path:
                continue
            style = styles[run["path"]]
            policy, count, delay = style
            label = run["display_name"]
            color = colors[condition_key(run["config"], run["summary"])]
            dash = "solid"
            if use_policies:
                color = POLICY_COLORS[policy]
                label = policy.split(" / ")[0].title()
                if not workers:
                    label += f" · {count} workers"
                if delays:
                    ms = delay[0][0] * 1000 if delay else 0
                    label += f" · {ms:g} ms"
                    dash = "dashed" if delay and view != "Inspect" else "solid"
                if repeats[style] > 1:
                    label += f" · {run['display_name']}"
            detail = f'{run["config_label"]} — {config_description(run["config"])}'
            tooltip = f'{escape(detail)}<br>{escape(run["name"])}<br>{{@elapsed}} s · {{@throughput}} samples/s'
            lines.append((label, color, dash, tooltip, frame))
        if not lines:
            continue
        key = f"throughput-{panel_id}-{workers}"
        render_lines(lines, title, key, "elapsed", "throughput", X, Y, time_axis(*x_range), {"min": 0, "max": y_max})


def paired_plot(run, interval, time_range, workers, panel_id):
    rates = pd.DataFrame(interval_points(run["progress"], interval), columns=["elapsed", "throughput"])
    if not rates["throughput"].count() or not workers:
        st.info("The linked view needs root updates and at least one worker with aligned CPU measurements.")
        return
    rates.columns = ["Interval end (s)", "Samples/s"]
    rates["Interval start (s)"] = rates.iloc[:, 0].shift(fill_value=0)
    datasets = [{"source": rates}]
    series = [{"name": "Throughput", "type": "line", "showSymbol": False,
               "encode": {"x": "Interval end (s)", "y": "Samples/s",
                          "tooltip": ["Interval start (s)", "Interval end (s)", "Samples/s"]}}]
    for worker in workers:
        points = [(r["aligned_s"], r["host_cpu_percent"]) for r in run["resources"]
                  if r["node"] == worker and r.get("aligned_s") is not None and r.get("host_cpu_percent") is not None]
        series.append({"name": worker, "type": "line", "showSymbol": False, "datasetIndex": len(datasets),
                       "xAxisIndex": 1, "yAxisIndex": 1,
                       "encode": {"x": "Sample time (s)", "y": "Host CPU (%)", "tooltip": ["Sample time (s)", "Host CPU (%)"]}})
        datasets.append({"source": pd.DataFrame(points, columns=["Sample time (s)", "Host CPU (%)"])})
    start, end = time_range or (0, rates["Interval end (s)"].max())
    axis = {**time_axis(start, end), "axisPointer": {"show": True, "snap": False}}
    grid = {"left": PLOT_LEFT, "right": 16, "outerBoundsMode": "none"}
    spec = {
        "dataset": datasets, "series": series, "animation": False, "color": list(PALETTE),
        "title": [chart_title("Training throughput"), chart_title("Host CPU utilization", 250)],
        "grid": [dict(grid, top=28, height=158), dict(grid, top=278, height=158)],
        "xAxis": [dict(axis, gridIndex=0), dict(axis, gridIndex=1, name=X, nameLocation="middle", nameGap=28)],
        "yAxis": [{"type": "value", "name": "Samples/s", "nameLocation": "middle", "nameGap": 42},
                  {"type": "value", "gridIndex": 1, "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}}],
        "legend": {**LEGEND, "data": workers, "top": 523},
        "axisPointer": {"link": [{"xAxisIndex": [0, 1]}]}, "tooltip": {"trigger": "axis"},
        "dataZoom": [{"type": "inside", "xAxisIndex": [0, 1], "filterMode": "none"},
                     {"type": "slider", "xAxisIndex": [0, 1], "filterMode": "none", "brushSelect": True,
                      "backgroundColor": "rgba(128,138,150,0.12)", "borderColor": "rgba(128,138,150,0.45)",
                      "fillerColor": "rgba(71,136,199,0.16)", "moveHandleStyle": {"opacity": 0.35},
                      "top": 488, "height": 20, "left": grid["left"], "right": grid["right"], "showDataShadow": False}],
        "toolbox": {"feature": {"dataZoom": {"xAxisIndex": [0, 1], "yAxisIndex": [0, 1], "filterMode": "none",
                                             "title": {"zoom": "Toggle box zoom", "back": "Undo zoom"},
                                             "emphasis": ZOOM_EMPHASIS},
                                "restore": {}, "saveAsImage": {"type": "svg", "name": "throughput_and_cpu"}}},
    }
    st.echarts_chart(spec, renderer="svg", height=561 + 24 * ((len(workers) - 1) // 4), key=f"paired-{panel_id}")
    st.caption("Use the range slider for time only, or box zoom for time and values. CPU tooltips show aligned sample times.")
