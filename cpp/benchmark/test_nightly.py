"""Regression tests for the nightly benchmark checks, without a storage server."""

import json
import re
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import nightly


class NightlyTest(unittest.TestCase):
    def setUp(self):
        timing = dict(run_type="iteration", time_unit="ms", real_time=2, iterations=1)
        self.records = [
            dict(timing, name="Typical/NewScan/7", expected_rows=123, **{"rows/s": 61500, "throughput(GB/s)": 1}),
            dict(
                timing,
                name="Typical/OpenManyFormatReadersRSS_Parquet/0/50/iterations:1/real_time",
                reader_count=50,
                **{"rss_reader_delta(KB)": 4096},
            ),
            dict(
                timing,
                name="Typical/CrtReader/ConcurrentOpenRead/format:1/crt:1/readers:4/manual_time",
                expected_rows=100,
                readers=4,
                **{"rows/s": 50000, "throughput(MB/s)": 1},
            ),
            dict(
                timing,
                name="Typical/OpenManyFormatReadersRSS_Vortex/1/50/iterations:1/real_time",
                reader_count=50,
                **{"rss_reader_delta(KB)": 2048},
            ),
            dict(
                timing,
                name="Typical/MilvusStorage_Take_Vortex_1T/1/250/1/real_time",
                expected_rows=250,
                vector_bytes_per_row=512,
                **{"rows/s": 125000, "throughput(MB/s)": 70},
            ),
        ]
        self.names = [r["name"] for r in self.records]

    def test_registration(self):
        for invalid in ("", "  \n", "Other/Scan", "Typical/A\nTypical/A"):
            with self.assertRaises(ValueError):
                nightly.registrations(invalid)

    def test_each_run_must_match_registration(self):
        expected = nightly.registrations("\n".join(reversed(self.names)))
        self.assertEqual(set(nightly.measurements(self.records, expected)), set(self.names))
        for invalid in (
            self.records[:-1],
            self.records[:-1] + [self.records[0]],
            self.records + [dict(self.records[0], name="Typical/Unexpected")],
        ):
            with self.assertRaises(ValueError):
                nightly.measurements(invalid, expected)

    def test_reject_bad_measurement(self):
        for change in (
            {"skipped": True},
            {"error_occurred": True, "error_message": "cleanup failed"},
            {"time_unit": "minutes"},
            {"real_time": float("nan")},
            {"iterations": 0},
            {"rows/s": 0},
            {"rows/s": 123 * 1000},
            {"throughput(GB/s)": -1},
            {"run_type": "aggregate"},
        ):
            records = deepcopy(self.records)
            records[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                nightly.measurements(records, self.names)

    def test_reject_short_chunk_read(self):
        chunk = next(r for r in self.records if "/ConcurrentOpenRead/" in r["name"])
        chunk["rows/s"] = 500  # Only one row in 2 ms.
        with self.assertRaisesRegex(ValueError, "rows per iteration"):
            nightly.measurements(self.records, self.names)

    def test_reader_counts_follow_registered_parameters(self):
        for record, counter in ((self.records[1], "reader_count"), (self.records[2], "readers")):
            with self.subTest(counter=counter), patch.dict(record, {counter: 1}):
                with self.assertRaisesRegex(ValueError, "reader count"):
                    nightly.measurements(self.records, self.names)

    def test_reject_take_missing_vector_bytes(self):
        take = next(r for r in self.records if "MilvusStorage_Take_" in r["name"])
        take["throughput(MB/s)"] = 1
        with self.assertRaisesRegex(ValueError, "vector"):
            nightly.measurements(self.records, self.names)

    def test_three_runs_and_baseline(self):
        runs = []
        for i in (1, 2, 3):
            record = self.records[0]
            record.update({"real_time": i * 1000, "time_unit": "us", "rows/s": 123 * 1000 / i})
            runs.append(nightly.measurements(self.records, self.names))
        name = self.records[0]["name"]
        first = nightly.summarize(runs, {})
        self.assertEqual(first[name]["median_ms"], 2)
        self.assertAlmostEqual(first[name]["cv_pct"], 50)
        self.assertEqual(first[name]["mib_per_second"], 1024)
        self.assertIsNone(first[name]["change_pct"])
        self.assertTrue(any(case.get("rss_mib") == 4 for case in first.values()))
        previous = {name: {"median_ms": 4}}
        self.assertEqual(nightly.summarize(runs, previous)[name]["change_pct"], -50)
        with self.assertRaises(ValueError):
            nightly.summarize(runs[:2], {})

    def test_feishu_latency_and_variation_are_independent(self):
        report = {
            "commit": "current",
            "build": "7",
            "status": "passed",
            "runs": 3,
            "baseline_commit": "0123456789abcdef",
            "cases": {},
        }
        for delta, marker in (
            (20, "🔴 +20.0%"),
            (-12, "🟢 -12.0%"),
            (1, "🔴 +1.0%"),
            (-1, "🟢 -1.0%"),
            (0.5, "⚪ +0.5%"),
            (-0.2, "⚪ -0.2%"),
            (0, "⚪ +0.0%"),
            (None, "无基线"),
        ):
            with self.subTest(delta=delta):
                report["cases"]["Typical/Take/1000"] = {
                    "median_ms": 7.3,
                    "change_pct": delta,
                    "cv_pct": 11,
                    "warning": True,
                }
                payload = nightly.render_feishu(report)
                self.assertEqual(set(payload), {"commit", "build", "status", "lines"})
                self.assertEqual(payload["build"], "7")
                self.assertEqual(payload["commit"], "current")
                self.assertIn("1 项波动告警", payload["lines"][0])
                self.assertIn("0123456789ab", payload["lines"][1])
                self.assertEqual(payload["lines"][2], f"Typical/Take/1000\n7.300 ms · {marker} · CV 11.0% ⚠️")

    @patch.dict("os.environ", {"BENCHMARK_BASELINE": ""})
    @patch("nightly.subprocess.check_output")
    @patch("nightly.subprocess.run")
    def test_publish_and_preserve_last_success(self, run, registrations):
        groups = []

        def produce(args, **kwargs):
            (pattern,) = [arg.split("=", 1)[1] for arg in args if arg.startswith("--benchmark_filter=")]
            records = [r for r in self.records if re.search(pattern, r["name"])]
            groups.append([r["name"] for r in records])
            path = Path(args[-1].split("=", 1)[1])
            path.write_text(json.dumps({"context": {"num_cpus": 8}, "benchmarks": records}))

        run.side_effect = produce
        registrations.return_value = "\n".join(self.names)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "system-info.txt").write_text("first\n")
            nightly.main(output)
            scan, parquet_rss, read, vortex_rss, take = self.names
            self.assertEqual(groups, [[scan, read, take], [parquet_rss], [vortex_rss]] * 3)
            self.assertEqual(len(list(output.glob("run-*.json"))), 3)
            for i in range(1, 4):
                data = json.loads((output / f"run-{i}.json").read_text())
                self.assertEqual(data["context"]["num_cpus"], 8)
                self.assertEqual(data["benchmarks"], self.records)
            self.assertIn(f"{len(self.names)} cases", (output / "summary.html").read_text())
            self.assertIn("<th>Latency vs baseline</th>", (output / "summary.html").read_text())
            feishu = output / "summary.feishu.json"
            first = json.loads(feishu.read_text())
            self.assertEqual(first["status"], "passed")
            self.assertEqual(sum("无基线" in line for line in first["lines"]), len(self.records))

            # The previous suite can have renamed or retired cases.
            last = output / "last-success.json"
            retired = self.records.pop()["name"]
            added = "Typical/New<workload>+/size:99/real_time"
            self.records.append(dict(name=added, run_type="iteration", time_unit="ms", real_time=1, iterations=1))
            self.records.pop(1)
            registrations.return_value = "\n".join(r["name"] for r in self.records)
            (output / "system-info.txt").write_text("second\n")
            nightly.main(output)
            saved = last.read_text()
            current = json.loads(saved)
            self.assertEqual(current["baseline_commit"], "first")
            self.assertIsNone(current["cases"][added]["previous_ms"])
            self.assertNotIn(retired, current["cases"])
            self.assertEqual(current["expected_cases"], len(self.records))
            self.assertEqual(current["cases"][self.names[0]]["change_pct"], 0)
            self.assertIn("New&lt;workload&gt;", (output / "summary.html").read_text())
            self.assertIn("⚪ +0.0%", (output / "summary.html").read_text())
            lines = json.loads(feishu.read_text())["lines"]
            self.assertTrue(any(self.names[0] in line and "⚪ +0.0%" in line for line in lines))
            self.assertTrue(any(added in line and "无基线" in line for line in lines))
            self.assertFalse(any(retired in line for line in lines))

            self.records[0].update(error_occurred=True, error_message="cleanup failed <test>")
            with self.assertRaisesRegex(SystemExit, "cleanup failed"):
                nightly.main(output)
            self.assertIn("&lt;test&gt;", (output / "summary.html").read_text())
            self.assertEqual(last.read_text(), saved)
            failed = json.loads(feishu.read_text())
            self.assertEqual(failed["status"], "failed")
            self.assertNotIn("cleanup failed", feishu.read_text())
            self.assertNotIn(self.names[0], feishu.read_text())

            registrations.return_value = ""
            run.reset_mock()
            with self.assertRaisesRegex(SystemExit, "registration"):
                nightly.main(output)
            run.assert_not_called()
            self.assertEqual(last.read_text(), saved)


if __name__ == "__main__":
    unittest.main()
