"""Test saved run analysis."""
from pathlib import Path
import tempfile
import unittest
import yaml
from dashboard.analysis import compare_instrumentation, interval_points, read_run
from disttrain.metrics import MetricsRecorder


class AnalysisTests(unittest.TestCase):
    def test_snapshot_metadata_and_partial_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.yaml").write_text(yaml.safe_dump(dict(mode="async", nodes=[
                dict(id="root", role="root_ps"), dict(id="eval", role="eval")])))
            root = MetricsRecorder(path / "root.metrics")
            root.record("updates", 1.0000123, 10, 320, 10, 32, 1, 0, 0)
            root.record("updates", 2.0000123, 20, 672, 21, 64, 2, 320, 2)
            root.record("accounting", 21, 672, 1, 32, 4)
            root.record("resources", 1.5, .5, 1.51, 30, None, 20, 1048576, None, None, "all", None, None)
            root.close()
            evaluator = MetricsRecorder(path / "eval.metrics")
            evaluator.record("evaluations", 15, 480, 1.23456789, 1.5, 1.7, 72, .8, 100)
            evaluator.close()
            run = read_run(path)
            self.assertEqual(run["evaluations"][0]["samples"], 480)  # no root version-15 record needed
            self.assertEqual(run["evaluations"][0]["root_elapsed"], 1.23456789)
            self.assertEqual(run["accounting"]["partial_discarded_samples"], 4)
            self.assertEqual(len(run["resources"]), 1)
            self.assertGreater(run["recording_windows"]["root"], 0)
            self.assertTrue(any("differs" in w for w in run["warnings"]))
            intervals = interval_points(run["progress"])
            self.assertAlmostEqual(intervals[1]["throughput"], 352)
            self.assertEqual(intervals[1]["aggregate"], 1.1)
            self.assertAlmostEqual(run["progress"][-1]["staleness_mean"], 320 / 672)
            self.assertTrue(any(point["component"] == "record:updates" for point in run["overhead"]))

    def test_zero_duration_and_counter_regression_are_not_rates(self):
        points = interval_points([dict(version=1, samples=32, elapsed=0, contributions=1),
                                  dict(version=2, samples=64, elapsed=0, contributions=2),
                                  dict(version=1, samples=32, elapsed=1, contributions=1)])
        self.assertTrue(all(p["throughput"] is None for p in points))

    def test_display_grouping_and_invalid_intervals(self):
        progress = [dict(version=i, samples=i * 32, contributions=i, elapsed=i * .125) for i in range(1, 6)]
        grouped = interval_points(progress, .5)
        self.assertEqual([p["elapsed"] for p in grouped], [.5, .625])
        self.assertTrue(all(p["throughput"] == 256 for p in grouped))
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                interval_points(progress, invalid)

    def test_explicit_baseline_repeats_and_work_matching(self):
        runs = []
        for name, enabled, training_s, wall_s in (
            ("off1", False, 10, 20),
            ("off2", False, 12, 22),
            ("on1", True, 15, 30),
            ("on2", True, 18, 33),
        ):
            runs.append(dict(
                name=name,
                path=str(Path(name).resolve()),
                config=dict(nodes=[dict(id="root", role="root_ps")], metrics=dict(enabled=enabled)),
                summary=dict(outcome="success", mode="local", started_at=100, finished_at=100 + wall_s),
                final_result=dict(samples=96, elapsed=training_s),
            ))

        baselines = [run["path"] for run in runs[:2]]
        baseline, instrumented = compare_instrumentation(runs, baselines)
        self.assertEqual(baseline["training"]["median"], 11)
        self.assertEqual(instrumented["count"], 2)
        self.assertEqual(instrumented["training"]["slowdown"], 50)
        self.assertEqual(instrumented["launcher"]["slowdown"], 50)
        self.assertEqual((instrumented["training"]["low"], instrumented["training"]["high"]), (15, 18))

        with self.assertRaisesRegex(ValueError, "equal applied-sample"):
            compare_instrumentation([*runs[:-1], dict(runs[-1], final_result=dict(samples=95, elapsed=18))], baselines)
        changed_config = dict(runs[-1]["config"], training=dict(batch_size=999))
        with self.assertRaisesRegex(ValueError, "matching config"):
            compare_instrumentation([*runs[:-1], dict(runs[-1], config=changed_config)], baselines)

    def test_failed_run_without_measurements(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.yaml").write_text(yaml.safe_dump(dict(nodes=[dict(id="root", role="root_ps")])))
            (path / "summary.json").write_text(json.dumps(dict(outcome="failed", mode="local")))
            run = read_run(path)
            self.assertEqual(run["summary"]["outcome"], "failed")
            self.assertEqual(run["progress"], [])
            self.assertIn("No CSV measurements available.", run["warnings"])

    def test_malformed_measurements_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.yaml").write_text(yaml.safe_dump(dict(nodes=[dict(id="root", role="root_ps")])))
            folder = path / "root.metrics"
            folder.mkdir()
            (folder / "updates.csv").write_text("unexpected,columns\n1,2\n")
            with self.assertRaisesRegex(ValueError, "unexpected CSV columns"):
                read_run(path)
