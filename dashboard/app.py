"""Explore collected training runs."""
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from dashboard.analysis import (compare_instrumentation, condition_summary, overhead_rows,
                      read_run, run_summary, scan_runs, config_description, policy_order)
from dashboard.chart_colors import PALETTE
from dashboard.line_charts import resource_plot, training_plot
from dashboard.throughput_plot import paired_plot, throughput_plot
from dashboard.analysis_plots import METRICS, ROLE_DASHES, baseline_plot, overhead_plot


@st.cache_data(show_spinner=False, max_entries=128)
def load_run(path, refresh):
    return read_run(path)


@st.cache_data(show_spinner=False, max_entries=8)
def catalog(path, refresh):
    return scan_runs(path)


def show_all(options, key):
    return len(options) > 6 and st.checkbox("Show all", key=f"{key}-expanded")


def checklist_rows(options, key, selected, names, expanded):
    scroll = len(options) > 6 and not expanded
    with st.container(height=240 if scroll else "content", border=False,
                      key=f"checklist-{'scroll' if scroll else 'open'}-{key}"):
        for option in options:
            widget = f"{key}-item-{option}"
            st.session_state[widget] = option in selected
            def changed(option=option, widget=widget):
                values = set(st.session_state[key])
                if st.session_state[widget]:
                    values.add(option)
                else:
                    values.discard(option)
                st.session_state[key] = list(values)
            st.checkbox(names.get(option, option) if names else option, key=widget, on_change=changed, width="stretch")


def checklist(label, options, key, default=(), names=None, bulk=False):
    with st.container(key=f"ui-checklist-{key}"):
        selected = set(st.session_state.setdefault(key, list(default)))
        seen = set(st.session_state.get(f"{key}-seen", []))
        selected.update(set(default) - seen)
        st.session_state[f"{key}-seen"] = list(seen | set(options) | set(default))
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"{label} — {len(selected & set(options))} selected / {len(options)} available")
            expanded = show_all(options, key)
        if bulk:
            with st.container(horizontal=True, gap="small"):
                if st.button("All", key=f"{key}-all", help="Select all matching items"):
                    selected.update(options)
                if st.button("Clear", key=f"{key}-clear", help="Clear this selection"):
                    selected.clear()
        checklist_rows(options, key, selected, names, expanded)
        st.session_state[key] = list(selected)
        return selected


def table(rows):
    if not rows:
        return
    frame = pd.DataFrame(rows)
    labels = {"condition": "Configuration", "samples": "Applied samples", "updates": "Root updates",
              "training_s": "Training time (s)", "launcher_s": "Launcher time (s)",
              "samples_per_s": "Samples/s", "accuracy": "Accuracy (%)", "loss": "Loss",
              "role_ms": "Recording (ms)", "resource_ms": "Sampling (ms)", "writer_ms": "Writer CPU (ms)",
              "role_us": "Recording/call (µs)", "fraction": "Recording time (%)", "queue_ms": "Queue wait (ms)",
              "window_s": "Recorder lifetime (s)", "slowdown": "Change (%)"}
    if "metric" in frame:
        frame["metric"] = frame["metric"].map(lambda key: labels.get(key, key.replace("_", " ").capitalize()))
    columns = {}
    counts = {"samples", "updates", "evaluated_version", "discarded_samples", "repeats", "measured", "count", "calls", "queue_events"}
    for key in frame.columns:
        label = labels.get(key, key.replace("_", " ").capitalize())
        columns[key] = (st.column_config.NumberColumn(label, format="%d" if key in counts else "%.2f")
                        if pd.api.types.is_numeric_dtype(frame[key]) else st.column_config.TextColumn(label))
    st.dataframe(frame, hide_index=True, width="stretch", column_config=columns)


def panel(runs, panel_id, initial, colors, time_range, compact=False, inspect=False):
    with st.container(border=True, key=f"ui-panel-{panel_id}"):
        if compact:
            controls, chart = st.container(), st.container()
        else:
            chart, controls = st.columns([4, 1])
        with controls:
            metric = st.selectbox("Metric", list(METRICS), index=list(METRICS).index(initial),
                                  format_func=lambda key: METRICS[key][1], key=f"metric-{panel_id}")
            source = METRICS[metric][0]
            axes = (["root_elapsed", "samples", "done_root_s"] if source == "evaluations"
                    else ["aligned_s", "t_s"] if source == "resources" else ["elapsed"])
            if metric in ("result_delay_s", "snapshot_wait_s"):
                axes = ["root_elapsed"]
            x = axes[0]
            if len(axes) > 1:
                x = st.selectbox("Axis", axes, format_func={
                    "samples": "Applied samples", "root_elapsed": "Model availability",
                    "done_root_s": "Evaluation completion", "aligned_s": "Root time",
                    "t_s": "Node-local time"}.get, key=f"axis-{panel_id}-{metric}")
            interval, nodes = 0.1, None
            if source == "intervals":
                interval = st.number_input("Display interval (s)", min_value=0.001, value=1.0 if metric == "throughput" else 0.1,
                                           key=f"interval-{panel_id}", help="Groups recorded counter differences; does not change collection.")
            resource_window = None
            if source == "resources":
                display = st.segmented_control("Resource display", ["Raw", "Averaged"], default="Raw", required=True,
                                               key=f"resource-display-{panel_id}")
                if display == "Averaged":
                    resource_window = st.number_input("Display window (s)", min_value=0.01, value=1.0, key=f"resource-window-{panel_id}")
                    st.caption("CPU/network: duration-weighted interval means. Memory/frequency: mean of observations. Windows can hide peaks; gaps are not filled.")
            if metric == "throughput":
                if inspect:
                    view = "With worker CPU" if st.checkbox("Link worker CPU plot", key=f"worker-cpu-{panel_id}",
                                                        help="Adds a CPU plot below throughput with a shared time cursor and zoom.") else "Inspect"
                else:
                    view = st.segmented_control("Group runs", ["By worker count", "Overlay"], default="By worker count",
                                                required=True, key=f"throughput-view-{panel_id}")
            with st.expander("Visible lines", type="compact"):
                config_names = list(dict.fromkeys(run["config_label"] for run in runs))
                configs = checklist("Configurations", config_names, f"line-configs-{panel_id}", default=config_names)
                active_runs = [run for run in runs if run["config_label"] in configs]
                if source in ("resources", "overhead"):
                    roles = [role for role in ROLE_DASHES if any(node["role"] == role for run in active_runs for node in run["config"]["nodes"])]
                    roles = checklist("Roles", roles, f"roles-{panel_id}", default=roles)
                    available = [(run["path"], node["id"]) for run in runs for node in run["config"]["nodes"]]
                    ids = [(run["path"], node["id"]) for run in active_runs for node in run["config"]["nodes"] if node["role"] in roles]
                    names = {(run["path"], node["id"]): f'{run["display_name"]} / {node["id"]}' for run in runs for node in run["config"]["nodes"]}
                    nodes = checklist("Lines", ids, f"devices-{panel_id}", default=available, names=names, bulk=True) & set(ids)
                else:
                    paths = [run["path"] for run in active_runs]
                    selected = checklist("Runs", paths, f"lines-{panel_id}", default=[run["path"] for run in runs],
                                         names={run["path"]: run["display_name"] for run in runs}, bulk=True)
                    active_runs = [run for run in active_runs if run["path"] in selected]
                st.caption("Use these checkboxes to choose which runs or devices to plot.")
            if metric == "throughput" and view == "With worker CPU" and active_runs:
                run = active_runs[0]
                workers = [n for n in run["config"]["nodes"] if n["role"] == "worker"]
                aligned = {r["node"] for r in run["resources"] if r.get("aligned_s") is not None
                           and r.get("host_cpu_percent") is not None}
                ids = [n["id"] for n in workers if n["id"] in aligned]
                delayed = [n["id"] for n in workers if n["id"] in aligned and n.get("delay_s")]
                defaults = (delayed[:1] + [node for node in ids if node not in delayed] + delayed[1:])[:2]
                selected_cpu = checklist("Worker hosts", ids, f"paired-cpu-{panel_id}-{run['path']}", default=defaults)
                missing = [n["id"] for n in workers if n["id"] not in aligned]
                if missing:
                    st.caption("No aligned CPU measurements: " + ", ".join(missing))
            focus_path = None
            if metric == "throughput" and len(active_runs) > 1:
                options = {run["path"]: run["display_name"] for run in active_runs}
                focus_path = st.selectbox("Isolate line", list(options), index=None, format_func=options.get,
                                          placeholder="All visible lines", key=f"isolate-{panel_id}",
                                          help="Choose a line directly. Clear the field to return to your checked runs.")
            help_text = {"evaluations": "Snapshot work and time are carried with each evaluation. Completion/delay require clock alignment; delays are not network latency.",
                         "resources": "Host metrics include other processes. Do not sum colocated nodes. Node-local time does not show cross-device overlap.",
                         "overhead": "Recording fractions are not slowdown. Background and role costs overlap; check queue waits first.",
                         "progress": "Counts are cumulative. Equal root updates need not represent equal work. Staleness is measured in root updates.",
                         "intervals": "Rates use recorded counter differences; the final interval may be shorter."}
            with st.expander("Panel details", type="compact"):
                st.caption(help_text[source])
                if st.button("Remove panel", key=f"remove-{panel_id}"):
                    st.session_state.panels = [item for item in st.session_state.panels if item[0] != panel_id]
                    st.rerun()
        with chart:
            if metric == "throughput":
                if view == "With worker CPU" and active_runs:
                    paired_plot(active_runs[0], interval, time_range, [node for node in ids if node in selected_cpu], panel_id)
                else:
                    throughput_plot(active_runs, interval, colors, time_range, panel_id, view, focus_path)
                return
            if source in ("progress", "evaluations", "intervals"):
                training_plot(active_runs, metric, x, interval, colors, time_range, panel_id)
                return
            if source == "resources":
                resource_plot(active_runs, metric, x, nodes, colors, resource_window, time_range, panel_id)
            else:
                overhead_plot(active_runs, metric, nodes, colors, panel_id)


def baseline_comparison(runs):
    paths = [run["path"] for run in runs]
    baselines = checklist("Baseline runs (optional)", paths, "baselines",
                          names={run["path"]: run["display_name"] for run in runs}) & set(paths)
    if baselines:
        try:
            comparison = compare_instrumentation(runs, baselines)
            table([dict(settings=row["label"], repeats=row["count"], samples=row["samples"],
                        period=period, **row[period]) for row in comparison for period in ("training", "launcher")])
            for period in ("training", "launcher"):
                baseline_plot(comparison, period)
            st.caption("Slowdown is percent change from the baseline median. Low/high are observed ranges, not confidence intervals. "
                       "Matching saved settings cannot verify identical code or environment.")
        except ValueError as error:
            st.warning(str(error))


def main():
    st.set_page_config(page_title="Training runs", layout="wide")
    st.html(Path(__file__).with_name("dashboard.css"))
    with st.container(key="ui-main"):
        render_dashboard()


def render_dashboard():
    sidebar = st.sidebar.container(key="ui-sidebar")
    st.title("Training runs")
    directory = sidebar.text_input("Run directory", "logs")
    st.session_state.setdefault("refresh", 0)
    if sidebar.button("Refresh runs"):
        st.session_state.refresh += 1
        load_run.clear()
        catalog.clear()
    refresh = st.session_state.refresh
    sidebar.caption("Refresh after copying or replacing runs. Measurements are read only for selected runs.")
    view = sidebar.segmented_control("View", ["Compare runs", "Inspect run"], default="Compare runs",
                                     required=True, key="dashboard-view")
    try:
        entries = catalog(str(Path(directory).expanduser().resolve()), refresh)
    except (OSError, ValueError) as error:
        st.error(str(error))
        return
    if not entries:
        st.info("No run directories containing config.yaml found.")
        return
    workloads = sorted({entry["workload"] for entry in entries})
    cross_workload = sidebar.checkbox("Allow cross-workload comparison")
    with sidebar:
        workloads = checklist("Workloads", workloads, "workloads", default=workloads) if cross_workload else [st.selectbox("Workload", workloads)]
    policies = sorted({entry["policy"] for entry in entries if entry["workload"] in workloads}, key=policy_order)
    with sidebar:
        policies = checklist("Policies", policies, "policies", default=policies)
    if view == "Compare runs":
        include_partial = sidebar.checkbox("Include failed or incomplete runs")
        eligible = [row for row in entries if row["workload"] in workloads
                    and (include_partial or row["outcome"] == "success")]
        key = "selected_runs"
        selected = set(st.session_state.setdefault(key, []))
        names = {row["path"]: row["name"] for row in eligible}
        active = selected.intersection(names)
        with sidebar.container(key="ui-checklist-runs"):
            review = st.session_state.get("review-runs", False)
            st.caption(f"Runs · {len(active)} selected")
            search_row = st.container(horizontal=True, wrap=False, gap="xxsmall", vertical_alignment="center")
            query = search_row.text_input("Find runs by name", key="run-query", disabled=review,
                                      placeholder="Find runs…", label_visibility="collapsed")
            matches = [row["path"] for row in eligible if row["policy"] in policies
                       and query.casefold() in row["name"].casefold()]
            if review:
                options = [path for path in names if path in active]
                if search_row.button("Clear all", disabled=not active, help="Remove all runs in this comparison"):
                    st.session_state[key] = list(selected - active)
                    st.rerun()
            else:
                options = matches
                all_matched = bool(matches) and active.issuperset(matches)
                action = "Deselect" if all_matched else "Select"
                if search_row.button(action, disabled=not matches, help=f"{action} all matching runs"):
                    st.session_state[key] = list(selected.difference(matches) if all_matched else selected.union(matches))
                    st.rerun()
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                expanded = show_all(options, key)
                st.checkbox("Only selected", key="review-runs")
            if not review:
                st.caption(f"{len(matches)} matches · {len(active.intersection(matches))} selected")
            checklist_rows(options, key, selected, names, expanded)
            hidden = len(active.difference(matches))
            inactive = len(selected - active)
            if hidden or inactive:
                st.caption(f"{hidden} selected outside search/policy filters; {inactive} outside workload/status scope.")
        chosen = [row for row in eligible if row["path"] in active]
        if not chosen:
            st.info("Select runs in the sidebar to compare them.")
            return
    else:
        query = sidebar.text_input("Run name contains", key="inspect-query")
        filtered = [entry for entry in entries if entry["workload"] in workloads and entry["policy"] in policies
                    and query.casefold() in entry["name"].casefold()]
        if not filtered:
            st.info("No matching runs.")
            return
        with sidebar.container(key="inspect-run-picker", height=240 if len(filtered) > 6 else "content", border=False):
            path = st.radio("Run", [row["path"] for row in filtered],
                            format_func={row["path"]: f'{row["name"]} ({row["outcome"]})' for row in filtered}.get)
        chosen = [row for row in filtered if row["path"] == path]
    runs = []
    for entry in chosen:
        try:
            if entry["error"]:
                raise ValueError(entry["error"])
            run = load_run(entry["path"], refresh)
            run["name"] = entry["name"]
            runs.append(run)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
            st.error(f'{entry["name"]}: {error}')
            with st.expander(f'{entry["name"]}: saved metadata', type="compact"):
                st.json(entry["config"])
                st.json(entry["summary"])
    if not runs:
        return
    rows = [run_summary(run) for run in runs]
    labels = st.session_state.setdefault("config_labels", {})
    repeats = st.session_state.setdefault("repeat_labels", {})
    for entry in entries:
        key = entry["condition"]
        if not key:
            continue
        if key not in labels:
            labels[key] = f"Config {len(labels) + 1}"
        members = repeats.setdefault(key, [])
        if entry["path"] not in members:
            members.append(entry["path"])
    for run, row in zip(runs, rows):
        key = row["condition"]
        run["config_label"] = labels[key]
        run["display_name"] = f"{labels[key]} / run {repeats[key].index(run['path']) + 1}"
    colors = {key: PALETTE[i % len(PALETTE)] for i, key in enumerate(labels)}
    warnings = sum(len(set(run["warnings"])) for run in runs)
    st.caption(f"{len(runs)} runs · {len({row['condition'] for row in rows})} configurations · {warnings} warnings. Selection is in the sidebar.")
    if len(labels) > len(PALETTE):
        st.caption("The session has more configurations than palette colors; some colors repeat. Use config labels to distinguish them.")
    with st.expander("Selected configurations", expanded=True, type="compact"):
        with st.container(key="ui-config-summary"):
            seen = set()
            for run, row in zip(runs, rows):
                if row["condition"] in seen:
                    continue
                seen.add(row["condition"])
                key = row["condition"]
                description = escape(config_description(run["config"]))
                st.html(f'<div class="config-key"><span style="background:{colors[key]}"></span>'
                        f'{labels[key]} — {description}</div>')
        st.caption("Run numbers are session display aliases, not experiment repetition numbers. Full names appear on hover and in summaries.")
    layout = st.segmented_control("Layout", ["Stacked", "Two columns"], default="Stacked", required=True)
    time_range = None
    with st.expander("Shared time range", type="compact"):
        if st.checkbox("Set time range"):
            left, right = st.columns(2)
            start = left.number_input("Start (s)", value=0.0)
            end = right.number_input("End (s)", value=60.0)
            if end > start:
                time_range = [start, end]
            else:
                st.warning("End must be greater than start.")
        st.caption("Applies to root-time axes only, not samples or node-local time. Plot zoom remains panel-local.")
    st.session_state.setdefault("panels", [(0, "accuracy"), (1, "throughput"), (2, "host_cpu_percent")])
    st.session_state.setdefault("next_panel", 3)
    columns = st.columns(2) if layout == "Two columns" else [st.container()]
    for index, (panel_id, initial) in enumerate(st.session_state.panels):
        with columns[index % len(columns)]:
            panel(runs, panel_id, initial, colors, time_range, compact=layout == "Two columns", inspect=view == "Inspect run")
    if st.button("Add comparison"):
        st.session_state.panels.append((st.session_state.next_panel, "accuracy"))
        st.session_state.next_panel += 1
        st.rerun()
    with st.expander(f"Diagnostics ({warnings} warnings)", type="compact"):
        grouped = {}
        for run in runs:
            for warning in set(run["warnings"]):
                category = "Clock alignment" if "calibration" in warning or "clock mapping" in warning else "Run and recording checks"
                grouped.setdefault((category, warning), []).append(run["display_name"])
        for (category, warning), names in sorted(grouped.items()):
            text = f"{category}: {warning} ({', '.join(names)})"
            if category == "Clock alignment":
                st.info(text)
            else:
                st.warning(text)
        if view == "Inspect run":
            table(runs[0]["alignment"])
            st.json(runs[0]["summary"])
        st.caption("Use export_trace.py and Perfetto for operation timelines.")
    with st.expander("Run summaries", type="compact"):
        table([{**row, "condition": labels[row["condition"]]} for row in rows])
    with st.expander("Repetition summary", type="compact"):
        st.caption("Successful runs only. Medians and observed ranges, not confidence intervals. Curves remain individual repetitions.")
        table([{**row, "condition": labels[row["condition"]]} for row in condition_summary(rows)])
    with st.expander("Configuration differences and settings", type="compact"):
        st.caption("Config labels and colors remain fixed during this session. Seeds, instrumentation and launch settings participate in grouping.")
        configs = {}
        for run, row in zip(runs, rows):
            configs[labels[row["condition"]]] = dict(config={**run["config"], "nodes": {node["id"]: node for node in run["config"]["nodes"]}}, launch={
                key: run["summary"].get(key) for key in ("mode", "workdir", "python")})
        flattened = {label: pd.json_normalize(config, sep=".").iloc[0].to_dict() for label, config in configs.items()}
        fields = sorted({field for config in flattened.values() for field in config})
        differences = [{"Setting": field, **{label: str(config.get(field, "not specified"))
                        for label, config in flattened.items()}} for field in fields
                       if len({str(config.get(field, "not specified")) for config in flattened.values()}) > 1]
        table(differences)
        for label, config in configs.items():
            with st.expander(label, type="compact"):
                st.code(yaml.safe_dump(config, sort_keys=False), language="yaml")
    with st.expander("Measurement overhead details and baselines", type="compact"):
        table([dict(run=run["display_name"], **row) for run in runs for row in overhead_rows(run)])
        with st.expander("Raw overhead components", type="compact"):
            table([dict(run=run["display_name"], **row) for run in runs for row in run["overhead"]])
        baseline_comparison(runs)


if __name__ == "__main__":
    main()
