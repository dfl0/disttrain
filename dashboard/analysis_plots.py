"""Dashboard metrics and bar charts."""
from html import escape
from math import ceil, floor

import streamlit as st

from dashboard.analysis import condition_key, config_description, overhead_rows
from dashboard.chart_colors import PALETTE

ROLE_DASHES = {"root_ps": "solid", "edge_ps": "dashed", "worker": [8, 3, 2, 3], "eval": "dotted"}
METRICS = {
    "accuracy": ("evaluations", "Accuracy (%)", 1),
    "loss": ("evaluations", "Loss", 1),
    "result_delay_s": ("evaluations", "Evaluation result delay (s)", 1),
    "snapshot_wait_s": ("evaluations", "Snapshot availability to evaluation start (s)", 1),
    "samples": ("progress", "Applied training samples", 1),
    "throughput": ("intervals", "Training throughput (samples/s)", 1),
    "aggregate": ("intervals", "Aggregate size (contributions/update)", 1),
    "staleness_mean": ("progress", "Cumulative sample-weighted mean staleness", 1),
    "staleness_max": ("progress", "Cumulative maximum staleness", 1),
    "host_cpu_percent": ("resources", "Host CPU utilization (%)", 1),
    "host_memory_percent": ("resources", "Host memory utilization (%)", 1),
    "process_rss_bytes": ("resources", "Process resident memory (MiB)", 1 / 2**20),
    "host_network_tx_bytes_per_s": ("resources", "Host network transmit (MiB/s)", 1 / 2**20),
    "host_network_rx_bytes_per_s": ("resources", "Host network receive (MiB/s)", 1 / 2**20),
    "host_cpu_frequency_mhz": ("resources", "Host CPU frequency (MHz)", 1),
    "role_ms": ("overhead", "Role-thread recording wall time (ms)", 1),
    "resource_ms": ("overhead", "Resource sampling wall time (ms)", 1),
    "writer_ms": ("overhead", "Writer CPU time (ms)", 1),
    "fraction": ("overhead", "Recording time / recorder lifetime (%)", 1),
    "queue_ms": ("overhead", "Recorder queue wait (ms)", 1),
}
AXES = {"samples": "Applied samples", "root_elapsed": "Model availability (root elapsed s)",
        "done_root_s": "Evaluation completion (root elapsed s)", "elapsed": "Root training elapsed (s)",
        "aligned_s": "Root training elapsed (s)", "t_s": "Node-local runtime elapsed (s)"}


def overhead_plot(runs, metric, nodes, colors, panel_id):
    _, title, _ = METRICS[metric]
    categories, bars, missing = [], [], []
    for run in runs:
        before = len(bars)
        color = colors[condition_key(run["config"], run["summary"])]
        description = escape(config_description(run["config"]))
        for row in overhead_rows(run):
            node, value = row["node"], row[metric]
            if value is None or (run["path"], node) not in nodes:
                continue
            categories.append(f'{run["display_name"]} / {node}')
            detail = f'{description}<br>{escape(run["name"])} / {escape(node)}<br>{title}: {value:.3f}'
            bars.append({"value": value, "itemStyle": {"color": color}, "tooltip": {"formatter": detail}})
        if len(bars) == before:
            missing.append(run["display_name"])
    if not bars:
        st.info(f"No matching measurements or devices: {title}")
        return
    spec = {"title": chart_title(title), "tooltip": {"trigger": "item"},
            "grid": {"left": 64, "top": 42, "right": 16, "bottom": 8, "outerBoundsMode": "same"},
            "xAxis": {"type": "category", "data": categories, "axisLabel": {"rotate": 30, "hideOverlap": True}},
            "yAxis": {"type": "value", "name": title.split("(")[-1].rstrip(")")},
            "series": [{"type": "bar", "name": title, "data": bars, "barMaxWidth": 42}],
            "toolbox": {"feature": {"restore": {}, "saveAsImage": {"type": "svg", "name": metric}}}}
    st.echarts_chart(spec, renderer="svg", height=380, key=f"overhead-{panel_id}-{metric}")
    if missing:
        st.caption("No matching measurements or devices: " + ", ".join(missing))


def chart_title(text, top=0):
    return {"text": text, "left": 0, "top": top, "padding": 0, "textStyle": {"fontSize": 16}}


def baseline_plot(comparison, period):
    title = f"{period.capitalize()} time change"
    categories, bars, ranges, limits = [], [], [], [0]
    for index, row in enumerate(comparison):
        stats = row[period]
        median, low, high = stats["slowdown"], stats["low_pct"], stats["high_pct"]
        limits.extend((low, high))
        categories.append(row["label"])
        detail = (f'{escape(row["label"])}<br>Change: {median:.2f}%<br>Observed range: '
                  f'{low:.2f}% to {high:.2f}%<br>Repetitions: {row["count"]}')
        bars.append({"value": median, "tooltip": {"formatter": detail}})
        ranges.append([{"coord": [low, index]}, {"coord": [high, index]}])
    padding = max((max(limits) - min(limits)) * 0.05, 0.1)
    spec = {"title": chart_title(title), "tooltip": {"trigger": "item"},
            "grid": {"left": 8, "right": 20, "top": 36, "bottom": 24, "outerBoundsMode": "same"},
            "xAxis": {"type": "value", "name": "Change from baseline median (%)",
                      "nameLocation": "middle", "nameGap": 28,
                      "min": floor(min(limits) - padding), "max": ceil(max(limits) + padding)},
            "yAxis": {"type": "category", "data": categories, "inverse": True,
                      "axisLabel": {"width": 150, "overflow": "truncate"}},
            "series": [{"type": "bar", "data": bars, "barMaxWidth": 32, "itemStyle": {"color": PALETTE[0]},
                        "markLine": {"silent": True, "animation": False, "label": {"show": False},
                                     "lineStyle": {"type": "solid", "color": "#888"}, "symbol": "circle",
                                     "symbolSize": 5, "data": [{"xAxis": 0, "symbol": "none"}, *ranges]}}],
            "toolbox": {"feature": {"saveAsImage": {"type": "svg", "name": title}}}}
    st.echarts_chart(spec, renderer="svg", height=max(280, 60 * len(comparison)), key=f"baseline-{period}")
