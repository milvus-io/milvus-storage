"""Regression tests for the nightly benchmark checks, without a storage server."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import nightly


class NightlyTest(unittest.TestCase):
    def setUp(self):
        self.records = []
        for name, (_, _, rows) in nightly.CASES.items():
            record = dict(name=name, run_type="iteration", time_unit="ms", real_time=2, iterations=1)
            if rows is None:
                record.update({"reader_count": 10000, "rss_reader_delta(KB)": 4096})
            else:
                record.update({"rows/s": (rows or 25424) * 500, "throughput(GB/s)": 1})
            if name.startswith("Typical/CrtReader/"):
                record["readers"] = 16
            if rows == 0:
                record["expected_rows"] = 25424
            self.records.append(record)

    def test_matrix(self):
        names = list(nightly.CASES)
        self.assertEqual(len(names), 22)
        nightly.check_names(reversed(names))
        for invalid in (names[:-1], names[:-1] + [names[0]], names + ["Typical/Unexpected"]):
            with self.assertRaises(ValueError):
                nightly.check_names(invalid)

    def test_reject_bad_measurement(self):
        for change in (
            {"skipped": True},
            {"error_occurred": True, "error_message": "cleanup failed"},
            {"time_unit": "minutes"},
            {"real_time": float("nan")},
            {"iterations": 0},
            {"rows/s": 0},
            {"rows/s": 40960 * 1000},
            {"throughput(GB/s)": -1},
            {"run_type": "aggregate"},
        ):
            records = deepcopy(self.records)
            records[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                nightly.measurements(records)

    def test_reject_short_chunk_read(self):
        chunk = next(r for r in self.records if "/ConcurrentOpenRead/" in r["name"])
        chunk["rows/s"] = 500  # Only one row in 2 ms.
        with self.assertRaisesRegex(ValueError, "rows per iteration"):
            nightly.measurements(self.records)

    def test_reject_take_missing_vector_bytes(self):
        take = next(r for r in self.records if "MilvusStorage_Take_" in r["name"])
        take["throughput(GB/s)"] = 0.04
        with self.assertRaisesRegex(ValueError, "vector"):
            nightly.measurements(self.records)

    def test_three_runs_and_baseline(self):
        runs = []
        for i in (1, 2, 3):
            record = self.records[0]
            record.update({"real_time": i * 1000, "time_unit": "us", "rows/s": 40960 * 1000 / i})
            runs.append(nightly.measurements(self.records))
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

    @patch.dict("os.environ", {"BENCHMARK_BASELINE": ""})
    @patch("nightly.subprocess.check_output", return_value="\n".join(nightly.CASES))
    @patch("nightly.subprocess.run")
    def test_publish_and_preserve_last_success(self, run, registrations):
        def produce(args, **kwargs):
            path = Path(args[-1].split("=", 1)[1])
            path.write_text(json.dumps({"benchmarks": self.records}))

        run.side_effect = produce
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "system-info.txt").write_text("first\n")
            nightly.main(output)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(len(list(output.glob("run-*.json"))), 3)
            self.assertIn("22 cases", (output / "summary.html").read_text())

            # The previous suite can have renamed or retired cases.
            last = output / "last-success.json"
            previous = json.loads(last.read_text())
            added = self.records[0]["name"]
            previous["cases"]["retired"] = previous["cases"].pop(added)
            last.write_text(json.dumps(previous))
            (output / "system-info.txt").write_text("second\n")
            nightly.main(output)
            saved = last.read_text()
            current = json.loads(saved)
            self.assertEqual(current["baseline_commit"], "first")
            self.assertIsNone(current["cases"][added]["previous_ms"])
            self.assertNotIn("retired", current["cases"])

            self.records[0].update(error_occurred=True, error_message="cleanup failed <test>")
            with self.assertRaisesRegex(SystemExit, "cleanup failed"):
                nightly.main(output)
            self.assertIn("&lt;test&gt;", (output / "summary.html").read_text())
            self.assertEqual(last.read_text(), saved)

            registrations.return_value = ""
            with self.assertRaisesRegex(SystemExit, "registration"):
                nightly.main(output)
            self.assertEqual(run.call_count, 7)
            self.assertEqual(last.read_text(), saved)


if __name__ == "__main__":
    unittest.main()
