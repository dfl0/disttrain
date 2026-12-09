"""Read saved runs and calculate comparison metrics."""
import copy
import csv
import json
import math
import statistics
from pathlib import Path

import yaml

from tools.clock_alignment import ClockAlignment


def server_policies(config):
    return {node["id"]: node.get("mode", config.get("mode", "sync"))
            for node in config["nodes"] if node["role"] in ("root_ps", "edge_ps")}


def policy_label(config):
    policies = server_policies(config)
    root = next(node for node in config["nodes"] if node["role"] == "root_ps")
    edges = [node for node in config["nodes"] if node["role"] == "edge_ps"]
    if not edges:
        return f"{policies[root['id']]} / flat"
    edge_modes = {policies[node["id"]] for node in edges}
    label = next(iter(edge_modes)) if len(edge_modes) == 1 else ", ".join(
        f"{node['id']}={policies[node['id']]}" for node in edges)
    return f"root {policies[root['id']]} / edges {label} / hierarchical"


def worker_delays(config):
    return sorted((node["delay_s"], node["id"]) for node in config.get("nodes", [])
                  if node.get("role") == "worker" and isinstance(node.get("delay_s"), (int, float))
                  and node["delay_s"] > 0)


def config_description(config):
    count = sum(node["role"] == "worker" for node in config["nodes"])
    delays = ", ".join(f"{node}: {delay * 1000:g} ms" for delay, node in worker_delays(config))
    return f"{policy_label(config)}; {count} {'worker' if count == 1 else 'workers'}; {delays or 'no worker delay'}"


def read_run(directory):
    from disttrain.metrics import SCHEMAS
    directory = Path(directory)
    config = yaml.safe_load((directory / "config.yaml").read_text())
    if not isinstance(config, dict) or not isinstance(config.get("nodes"), list):
        raise ValueError(f"{directory}: config requires a nodes list")
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    run = dict(name=directory.name, path=str(directory.resolve()), config=config,
               summary=summary, progress=[], evaluations=[], resources=[], accounting={}, overhead=[], recordings={}, recording_windows={}, final_result={}, warnings=[])
    integers = {"version", "samples", "contributions", "aggregate_samples", "aggregate_contributions",
                "staleness_weighted_sum", "staleness_max", "eval_samples", "process_rss_bytes",
                "applied_contributions", "applied_samples", "discarded_contributions", "discarded_samples",
                "partial_discarded_samples", "records", "queue_full_events", "calls"}
    text_fields = {"component", "host_network_interface", "group", "label", "complete",
                   "host_throttled_now", "host_throttled_since_boot"}
    def read_csv(path, stream):
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(SCHEMAS[stream]):
                raise ValueError(f"{path}: unexpected CSV columns")
            records = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{path}: incomplete CSV record")
                records.append({key: None if value == "" else value if key in text_fields
                                else int(value) if key in integers else float(value)
                                for key, value in row.items()})
            return records
    clocks = ClockAlignment(directory, {node["id"]: node for node in config["nodes"]},
                            local=summary.get("mode") == "local")
    run["alignment"] = [clocks.describe(node["id"]) for node in config["nodes"]]
    found = False
    for node in config["nodes"]:
        node_id, role = node["id"], node["role"]
        folder = directory / f"{node_id}.metrics"
        if not folder.exists():
            if config.get("metrics", {}).get("enabled", True):
                run["warnings"].append(f"{node_id}: no CSV measurements (disabled, missing, or old run).")
            continue
        found = True
        if role == "root_ps" and (folder / "result.json").exists():
            run["final_result"] = json.loads((folder / "result.json").read_text())
        window = read_csv(folder / "recording_window.csv", "recording_window")
        if window:
            run["recording_windows"][node_id] = window[-1]["elapsed_s"]
        if not config.get("metrics", {}).get("enabled", True):
            continue
        run["overhead"].extend(dict(node=node_id, **point) for point in read_csv(folder / "overhead.csv", "overhead"))
        recording = read_csv(folder / "recording.csv", "recording")
        if recording:
            run["recordings"][node_id] = recording[-1]
        if not recording or recording[-1]["complete"] != "True":
            run["warnings"].append(f"{node_id}: CSV recording did not finish cleanly; data may be incomplete.")
        elif recording[-1]["queue_full_events"]:
            run["warnings"].append(f"{node_id}: recorder queue filled {recording[-1]['queue_full_events']} times; "
                                   f"producers waited {recording[-1]['queue_wait_s']:.6f}s.")
        if role == "root_ps":
            run["progress"] = read_csv(folder / "updates.csv", "updates")
            for point in run["progress"]:
                point["staleness_mean"] = point["staleness_weighted_sum"] / point["samples"] if point["samples"] else 0
                if all(mode == "sync" for mode in server_policies(config).values()):
                    point.pop("staleness_mean")
                    point.pop("staleness_max")
            accounting = read_csv(folder / "accounting.csv", "accounting")
            run["accounting"] = accounting[-1] if accounting else {}
        elif role == "eval":
            run["evaluations"] = read_csv(folder / "evaluations.csv", "evaluations")
            for point in run["evaluations"]:
                received = clocks.elapsed(node_id, "evaluation", point["received"])
                done = clocks.elapsed(node_id, "evaluation", point["done"])
                if received is not None and done is not None:
                    point["received_root_s"], point["done_root_s"] = received[0], done[0]
                    point["result_delay_s"] = done[0] - point["root_elapsed"]
                    point["snapshot_wait_s"] = received[0] - point["root_elapsed"]
                    point["alignment_error_s"] = max(received[1], done[1])
                    if received[2] or done[2]:
                        run["warnings"].append(f"{node_id}: evaluation outside calibration interval; drift uncertainty unknown.")
        resources = read_csv(folder / "resources.csv", "resources")
        outside = False
        for point in resources:
            aligned = clocks.elapsed(node_id, "runtime", point["t_s"])
            if aligned is not None:
                point["aligned_s"], point["alignment_error_s"], extrapolated = aligned
                outside |= extrapolated
            run["resources"].append(dict(node=node_id, **point))
        if resources and not clocks.elapsed(node_id, "runtime", resources[0]["t_s"]):
            run["warnings"].append(f"{node_id}: no clock mapping; resource plots use node-local time separately.")
        if outside:
            run["warnings"].append(f"{node_id}: resource samples outside calibration interval use nearest offset; drift uncertainty unknown.")
    if not found and config.get("metrics", {}).get("enabled", True):
        run["warnings"].append("No CSV measurements available.")
    if not summary:
        run["warnings"].append("No launcher summary: completion status unknown.")
    if summary and summary.get("outcome") != "success":
        run["warnings"].append(f"Launcher outcome: {summary.get('outcome', 'unknown')}")
    for node, status in summary.get("nodes", {}).items():
        if status.get("exit_code") != 0 or not status.get("cleanup_confirmed"):
            run["warnings"].append(f"{node}: nonzero/missing exit code or unconfirmed cleanup.")
        if status.get("metrics_status") in ("missing", "failed"):
            run["warnings"].append(f"{node}: metric collection {status['metrics_status']}")
    if run["progress"] and run["evaluations"] and run["progress"][-1]["version"] != run["evaluations"][-1]["version"]:
        run["warnings"].append("Last evaluated version differs from last recorded root version.")
    if not run["progress"] and not run["final_result"]:
        run["warnings"].append("No root update measurements.")
    if not run["evaluations"] and config.get("metrics", {}).get("enabled", True):
        run["warnings"].append("No evaluation measurements.")
    for before, after in zip(run["progress"], run["progress"][1:]):
        if after["version"] <= before["version"] or after["samples"] <= before["samples"] or after["elapsed"] < before["elapsed"]:
            run["warnings"].append("Non-monotonic root measurements; inspect this run before comparing.")
            break
    return run


def interval_points(progress, interval_s=0.1):
    """Group precise update records into display intervals without changing collection."""
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("display interval must be finite and positive")
    previous = dict(elapsed=0, samples=0, version=0, contributions=0)
    points = []
    last_seen = previous
    for index, current in enumerate(progress):
        if (current["version"] <= last_seen["version"] or current["samples"] < last_seen["samples"]
                or current["elapsed"] < last_seen["elapsed"]):
            points.append(dict(elapsed=current["elapsed"], throughput=None, aggregate=None))
            previous = last_seen = current
            continue
        last_seen = current
        dt = current["elapsed"] - previous["elapsed"]
        if dt < interval_s and index != len(progress) - 1:
            continue
        dv = current["version"] - previous["version"]
        ds = current["samples"] - previous["samples"]
        point = dict(elapsed=current["elapsed"], throughput=None, aggregate=None)
        if dt > 0 and ds >= 0 and dv > 0:
            point["throughput"] = ds / dt
        if dv > 0 and "contributions" in current and "contributions" in previous:
            dc = current["contributions"] - previous["contributions"]
            if dc >= 0:
                point["aggregate"] = dc / dv
        points.append(point)
        previous = current
    return points


def compare_instrumentation(runs, baseline_paths):
    """Compare repeated runs with matching work and configuration."""
    if not baseline_paths:
        return []
    baselines = {str(Path(path).resolve()) for path in baseline_paths}
    if not baselines <= {run["path"] for run in runs}:
        raise ValueError("every baseline must also be included among the selected runs")

    def signatures(run):
        config = copy.deepcopy(run["config"])
        metrics = dict(enabled=True, update_every=1, measure_overhead=True, trace_duration_s=0)
        metrics.update(config.pop("metrics", {}))
        monitoring = dict(enabled=True, interval_s=.5, interface=None, console=False)
        monitoring.update(config.pop("monitoring", {}))
        config["nodes"] = sorted(config["nodes"], key=lambda node: node["id"])
        # match launch settings as well as the training configuration
        config["launch_mode"] = run["summary"].get("mode")
        config["launch_workdir"] = run["summary"].get("workdir")
        config["launch_python"] = run["summary"].get("python")
        return json.dumps(config, sort_keys=True), json.dumps([metrics, monitoring], sort_keys=True)

    reference = next(run for run in runs if run["path"] in baselines)
    workload, reference_settings = signatures(reference)
    groups = {}
    sample_budget = None
    for run in runs:
        match, settings = signatures(run)
        if match != workload:
            raise ValueError(f"{run['name']}: baseline comparison requires matching config/launch settings except metrics and monitoring")
        if run["summary"].get("outcome") != "success":
            raise ValueError(f"{run['name']}: baseline comparison requires successful runs")
        if run["path"] in baselines and settings != reference_settings:
            raise ValueError("baseline repeats must use identical instrumentation settings")
        result = run["final_result"] or (run["progress"][-1] if run["progress"] else {})
        samples, elapsed = result.get("samples"), result.get("elapsed")
        if type(samples) is not int or samples <= 0 or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"{run['name']}: exact final work/timing unavailable; rerun with result.json support")
        if not all(key in run["summary"] for key in ("started_at", "finished_at")):
            raise ValueError(f"{run['name']}: launcher timestamps unavailable")
        wall = run["summary"]["finished_at"] - run["summary"]["started_at"]
        if not math.isfinite(wall) or wall <= 0:
            raise ValueError(f"{run['name']}: invalid launcher duration")
        if sample_budget is None:
            sample_budget = samples
        if samples != sample_budget:
            raise ValueError("baseline comparison requires equal applied-sample counts; update counts alone are insufficient")
        is_baseline = run["path"] in baselines
        group = groups.setdefault((is_baseline, settings), dict(baseline=is_baseline, settings=settings,
                                                               training=[], launcher=[], names=[]))
        group["training"].append(elapsed)
        group["launcher"].append(wall)
        group["names"].append(run["name"])
    reference_group = next(group for group in groups.values() if group["baseline"])
    result_rows = []
    for group in sorted(groups.values(), key=lambda group: not group["baseline"]):
        metrics, monitoring = json.loads(group["settings"])
        monitoring_active = monitoring["enabled"] and (metrics["enabled"] or monitoring["console"])
        label = ("Baseline: " if group["baseline"] else "") + (
            f"CSV {'on' if metrics['enabled'] else 'off'}; resources {'on' if monitoring_active else 'off'}; "
            f"trace {metrics['trace_duration_s']:g}s")
        row = dict(label=label, count=len(group["names"]), names=group["names"], baseline=group["baseline"],
                   samples=sample_budget, settings=group["settings"])
        for key in ("training", "launcher"):
            values = group[key]
            reference_median = statistics.median(reference_group[key])
            median = statistics.median(values)
            row[key] = dict(median=median, low=min(values), high=max(values),
                            slowdown=100 * (median / reference_median - 1),
                            low_pct=100 * (min(values) / reference_median - 1),
                            high_pct=100 * (max(values) / reference_median - 1))
        result_rows.append(row)
    return result_rows



def condition_key(config, summary):
    """Identify repetitions with identical saved settings."""
    config = copy.deepcopy(config)
    config["nodes"] = sorted(config["nodes"], key=lambda node: node["id"])
    settings = {"config": config, "launch": {key: summary.get(key)
                for key in ("mode", "workdir", "python")}}
    import hashlib
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def scan_runs(directory):
    """Read metadata without loading measurement streams."""
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    paths = [directory] if (directory / "config.yaml").exists() else sorted(
        path.parent for path in directory.rglob("config.yaml"))
    rows = []
    for path in paths:
        row = dict(name=str(path.relative_to(directory)) if path != directory else path.name,
                   path=str(path), outcome="unknown", workload="unknown", policy="unknown",
                   workers=None, condition="", config={}, summary={}, error="")
        try:
            config = yaml.safe_load((path / "config.yaml").read_text())
            if not isinstance(config, dict) or not isinstance(config.get("nodes"), list):
                raise ValueError("Config requires a nodes list")
            summary_file = path / "summary.json"
            summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
            if not isinstance(summary, dict):
                raise ValueError("Summary must be an object")
            row.update(config=config, summary=summary, outcome=summary.get("outcome", "unknown"),
                       workload=config.get("workload", "resnet_cifar10"), policy=policy_label(config),
                       workers=sum(node["role"] == "worker" for node in config["nodes"]),
                       condition=condition_key(config, summary))
        except (OSError, ValueError, TypeError, KeyError, StopIteration, yaml.YAMLError) as error:
            row["error"] = str(error) or "Config requires a root server"
        rows.append(row)
    return sorted(rows, key=lambda row: (policy_order(row["policy"]), row["workers"] or 0,
                                         worker_delays(row["config"]), row["condition"], row["name"]))


def run_summary(run):
    final = run["final_result"] or (run["progress"][-1] if run["progress"] else {})
    evaluation = run["evaluations"][-1] if run["evaluations"] else {}
    summary = run["summary"]
    elapsed = final.get("elapsed")
    samples = final.get("samples")
    return dict(run=run["name"], condition=condition_key(run["config"], summary),
                outcome=summary.get("outcome", "unknown"), samples=samples,
                updates=final.get("version"), training_s=elapsed,
                samples_per_s=samples / elapsed if samples is not None and elapsed and elapsed > 0 else None,
                launcher_s=summary["finished_at"] - summary["started_at"]
                if all(key in summary for key in ("started_at", "finished_at")) else None,
                accuracy=evaluation.get("accuracy"), loss=evaluation.get("loss"),
                evaluated_version=evaluation.get("version"),
                discarded_samples=run["accounting"].get("discarded_samples"))


def condition_summary(rows):
    """Summarize successful repetitions without averaging their curves."""
    groups = {}
    for row in rows:
        if row["outcome"] == "success":
            groups.setdefault(row["condition"], []).append(row)
    result = []
    for condition, repeats in groups.items():
        for metric in ("samples", "training_s", "samples_per_s", "launcher_s", "accuracy", "loss"):
            values = [row[metric] for row in repeats if isinstance(row[metric], (int, float))
                      and math.isfinite(row[metric])]
            if values:
                result.append(dict(condition=condition, metric=metric, measured=len(values),
                                   repeats=len(repeats), median=statistics.median(values),
                                   minimum=min(values), maximum=max(values)))
    return result


def overhead_rows(run):
    rows = []
    for node in run["config"]["nodes"]:
        node_id = node["id"]
        components = {row["component"]: row for row in run["overhead"] if row["node"] == node_id}
        role = [row for key, row in components.items() if key.startswith("record:")
                and key not in ("record:resources", "record:temperatures")]
        resource = [components[key] for key in ("resource_sampling", "record:resources", "record:temperatures")
                    if key in components]
        def milliseconds(records):
            values = [row["wall_s"] for row in records if row["wall_s"] is not None]
            return sum(values) * 1000 if values else None
        role_ms = milliseconds(role)
        window = run["recording_windows"].get(node_id)
        recording = run["recordings"].get(node_id, {})
        writer = components.get("writer", {}).get("cpu_s")
        queue = components.get("queue_backpressure", {})
        wait = recording.get("queue_wait_s", queue.get("wall_s"))
        calls = sum(row["calls"] for row in role)
        rows.append(dict(node=node_id, role_ms=role_ms, resource_ms=milliseconds(resource),
                         writer_ms=writer * 1000 if writer is not None else None,
                         role_us=role_ms * 1000 / calls if calls and role_ms is not None else None,
                         fraction=role_ms / (window * 1000) * 100 if role_ms is not None and window and window > 0 else None,
                         queue_ms=wait * 1000 if wait is not None else None,
                         queue_events=recording.get("queue_full_events", queue.get("calls")),
                         window_s=window))
    return rows


def resource_windows(points, metric, axis, window_s):
    """Summarize one node's resource measurements in fixed display windows."""
    if not math.isfinite(window_s) or window_s <= 0:
        raise ValueError("display window must be finite and positive")
    rates = {"host_cpu_percent", "host_network_tx_bytes_per_s", "host_network_rx_bytes_per_s"}
    bins = {}
    for point in points:
        value, end = point.get(metric), point.get(axis)
        if value is None or end is None or not math.isfinite(value) or not math.isfinite(end):
            continue
        duration = point.get("interval_s") or 0
        if metric in rates:
            if duration <= 0:
                continue
            start = end - duration
            first, last = math.floor(start / window_s), math.ceil(end / window_s) - 1
        else:
            first = last = math.floor(end / window_s)
        for index in range(first, last + 1):
            weight = min(end, (index + 1) * window_s) - max(start, index * window_s) if metric in rates else 1
            if weight <= 0:
                continue
            bucket = bins.setdefault(index, [0, 0, 0, 0])
            bucket[0] += value * weight
            bucket[1] += weight
            bucket[2] += 1
            bucket[3] = max(bucket[3], point.get("alignment_error_s") or 0)
    result = []
    previous = None
    for index, (total, weight, count, error) in sorted(bins.items()):
        if previous is not None and index > previous + 1:
            result.append({axis: (previous + 1.5) * window_s, metric: None})
        result.append({axis: (index + 0.5) * window_s, metric: total / weight,
                       "display_window_s": window_s, "observations": count, "alignment_error_s": error})
        previous = index
    return result


def policy_order(label):
    if label.endswith("/ flat"):
        return (0, 0 if label.startswith("sync") else 1, 0, label)
    root = 0 if label.startswith("root sync") else 1
    edge = label.split(" / edges ", 1)[-1].split(" / ", 1)[0]
    return (1, root, {"sync": 0, "async": 1}.get(edge, 2), label)
