"""Test dashboard selection and comparison data."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from streamlit.testing.v1 import AppTest

from dashboard.analysis import condition_key, condition_summary
from dashboard.analysis_plots import baseline_plot
from dashboard.line_charts import resource_plot


class DashboardTests(unittest.TestCase):
    def test_conditions_and_summaries(self):
        config = {"nodes": [{"id": "root", "role": "root_ps"},
                            {"id": "worker", "role": "worker", "delay_s": 0}], "training": {"seed": 0}}
        key = condition_key(config, {"mode": "ssh"})
        reordered = copy.deepcopy(config)
        reordered["nodes"].reverse()
        self.assertEqual(key, condition_key(reordered, {"mode": "ssh", "outcome": "failed"}))
        for changed in (dict(config, training={"seed": 1}), dict(config, mode="async")):
            self.assertNotEqual(key, condition_key(changed, {"mode": "ssh"}))
        self.assertNotEqual(key, condition_key(config, {"mode": "local"}))
        base = dict(condition=key, outcome="success", samples=100, training_s=10,
                    samples_per_s=10, launcher_s=12, accuracy=None, loss=None)
        summary = condition_summary([base, dict(base, training_s=20), dict(base, outcome="failed", training_s=999)])
        duration = next(row for row in summary if row["metric"] == "training_s")
        self.assertEqual((duration["median"], duration["minimum"], duration["maximum"]), (15, 10, 20))
        self.assertFalse(any(row["metric"] == "accuracy" for row in summary))

    def test_missing_alignment_and_display_do_not_mutate_records(self):
        run = dict(name="run", path="run", config_label="Config 1", display_name="run",
                   config={"nodes": [{"id": "root", "role": "root_ps"}]}, summary={},
                   resources=[dict(node="root", t_s=1, process_rss_bytes=2**20)])
        before = copy.deepcopy(run)
        args = ({("run", "root")}, {condition_key(run["config"], run["summary"]): "#abc"}, None, (0, 60), 0)
        with patch("dashboard.line_charts.st.echarts_chart") as chart, patch("dashboard.line_charts.st.info"):
            resource_plot([run], "process_rss_bytes", "aligned_s", *args)
            chart.assert_not_called()
            resource_plot([run], "process_rss_bytes", "t_s", *args)
            spec = chart.call_args.args[0]["baseOption"]
            self.assertEqual(list(spec["dataset"][0]["source"]["process_rss_bytes"]), [1])
            self.assertNotIn("max", spec["xAxis"])
        self.assertEqual(run, before)

    def test_baseline_observed_range_crosses_zero(self):
        row = dict(label="instrumented", count=3, training=dict(slowdown=2, low_pct=-4, high_pct=5))
        with patch("dashboard.analysis_plots.st.echarts_chart") as chart:
            baseline_plot([row], "training")
            spec = chart.call_args.args[0]
        series = spec["series"][0]
        self.assertEqual(series["data"][0]["value"], 2)
        self.assertEqual(series["markLine"]["data"][1], [{"coord": [-4, 0]}, {"coord": [5, 0]}])
        self.assertLessEqual(spec["xAxis"]["min"], -4)
        self.assertGreaterEqual(spec["xAxis"]["max"], 5)

    def test_inspection_and_refresh(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "repeat"
            path.mkdir()
            config = {"nodes": [{"id": "root", "role": "root_ps"}], "metrics": {"enabled": False}}
            (path / "config.yaml").write_text(yaml.safe_dump(config))
            summary = path / "summary.json"
            summary.write_text(json.dumps({"outcome": "success", "mode": "local"}))
            folder = path / "root.metrics"
            folder.mkdir()
            result = folder / "result.json"
            result.write_text(json.dumps(dict(samples=32, version=1, elapsed=1)))
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py"), default_timeout=15).run()
            next(field for field in app.sidebar.text_input if field.label == "Run directory").set_value(directory).run()
            app.segmented_control(key="dashboard-view").set_value("Inspect run").run()
            self.assertFalse(app.exception)
            self.assertEqual(next(table.value.iloc[0] for table in app.dataframe if "samples" in table.value.columns)["samples"], 32)
            result.write_text(json.dumps(dict(samples=64, version=2, elapsed=2)))
            summary.write_text(json.dumps({"outcome": "failed", "mode": "local"}))
            next(button for button in app.sidebar.button if button.label == "Refresh runs").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(next(table.value.iloc[0] for table in app.dataframe if "samples" in table.value.columns)["samples"], 64)
            self.assertEqual(next(table.value.iloc[0] for table in app.dataframe if "samples" in table.value.columns)["outcome"], "failed")
