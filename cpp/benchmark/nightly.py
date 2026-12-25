"""Run the fixed Typical matrix in fresh processes and publish Jenkins artifacts."""

import json
import math
import os
import platform
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from html import escape
from pathlib import Path

RUNS = 3
WARN_CV = 10
BENCHMARK = ["./build/Release/benchmark/benchmark", "--benchmark_filter=^Typical/"]

# Keep expectations independent of the binary. None denotes an RSS measurement,
# and zero denotes a chunk read whose row count depends on the file layout.
CASES = {}
for index, fmt in enumerate(("Parquet", "Vortex")):
    for suffix, operation, rows in (
        (f"MilvusStorage_Write_{fmt}/{index}", "Write + commit", 40960),
        (f"MilvusStorage_Read_{fmt}_1T/{index}/1", "Scan · 1 thread", 40960),
        (f"MilvusStorage_Read_{fmt}_8T/{index}/8", "Scan · 8 threads", 40960),
        (f"MilvusStorage_Take_{fmt}_1T/{index}/1000/1", "Take · 1,000 rows", 1000),
        (f"ReadProjection_{fmt}/{index}/1/8/1", "Project one column", 40960),
        (f"MilvusStorage_MultiReader_{fmt}/{index}/16/8", "Scan · 16 readers", 16 * 40960),
        (f"OpenManyFormatReadersRSS_{fmt}/{index}/10000/iterations:1", "Open 10,000 readers", None),
    ):
        CASES[f"Typical/{suffix}/real_time"] = (operation, fmt, rows)
    for mode, label in enumerate(("CRT off", "CRT on")):
        args = f"format:{index}/crt:{mode}/readers:16"
        CASES[f"Typical/CrtReader/ConcurrentOpenRead/{args}/manual_time"] = (f"Chunk · {label}", fmt, 0)
        CASES[f"Typical/CrtReader/ConcurrentOpenTake/{args}/rows:3/manual_time"] = (f"Take · {label}", fmt, 48)


def check_names(names):
    actual = Counter(names)
    expected = Counter(CASES.keys())
    if actual != expected:
        raise ValueError(f"missing {list(expected - actual)}, unexpected or duplicate {list(actual - expected)}")


def size_mib(record, metric, rate=False):
    # FormatBytes uses powers of 1024. Units may change with the iteration count.
    suffix = "/s" if rate else ""
    values = []
    for i, unit in enumerate(("B", "KB", "MB", "GB", "TB")):
        key = f"{metric}({unit}{suffix})"
        if key in record:
            values.append(record[key] * 1024.0 ** (i - 2))
    if len(values) != 1 or not math.isfinite(values[0]) or values[0] < 0 or (rate and values[0] == 0):
        raise ValueError(f"{record['name']} has missing or invalid {metric}")
    return values[0]


def measurements(records):
    check_names(record["name"] for record in records)
    results = {}
    for record in records:
        name = record["name"]
        if record.get("skipped") or record.get("error_occurred") or record.get("error_message"):
            raise ValueError(f"{name} failed or skipped: {record.get('error_message', 'no result')}")
        scale = {"ns": 1e-6, "us": 1e-3, "ms": 1, "s": 1000}.get(record.get("time_unit"))
        if (
            record.get("run_type") != "iteration"
            or record.get("run_name", name) != name
            or not scale
            or record.get("iterations", 0) <= 0
            or record.get("repetitions", 1) != 1
        ):
            raise ValueError(f"{name} has invalid timing metadata")
        ms = record["real_time"] * scale
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"{name} has invalid real time")
        result = results[name] = {"ms": ms}
        expected_rows = CASES[name][2]
        if expected_rows is None:
            if record.get("reader_count") != 10000:
                raise ValueError(f"{name} has an incorrect reader count")
            result["rss_mib"] = size_mib(record, "rss_reader_delta")
            continue

        rate = record["rows/s"]
        rows = rate * ms / 1000
        if expected_rows == 0:
            expected_rows = record.get("expected_rows", 0)
        if not math.isfinite(rows) or rows <= 0 or not math.isclose(rows, expected_rows):
            raise ValueError(f"{name} reported {rows} rows per iteration")
        if name.startswith("Typical/CrtReader/") and record.get("readers") != 16:
            raise ValueError(f"{name} has an incorrect reader count")
        result["rows"] = round(rows)
        result["rows_per_second"] = rate
        result["mib_per_second"] = size_mib(record, "throughput", rate=True)
        # The full-row Take includes at least one 128-dimensional float32 vector per row.
        if "MilvusStorage_Take_" in name and result["mib_per_second"] * 1024**2 < rate * 128 * 4:
            raise ValueError(f"{name} throughput omits vector data")
    return results


def summarize(runs, previous):
    if len(runs) != RUNS:
        raise ValueError(f"expected {RUNS} runs, got {len(runs)}")
    cases = {}
    for name, (operation, fmt, _) in CASES.items():
        samples = [run[name] for run in runs]
        if len({sample.get("rows") for sample in samples}) != 1:
            raise ValueError(f"{name} processed different row counts across runs")
        times = [sample["ms"] for sample in samples]
        median = statistics.median(times)
        cv = 100 * statistics.stdev(times) / statistics.mean(times)
        baseline = previous[name]["median_ms"] if name in previous else None
        if baseline is not None and (not math.isfinite(baseline) or baseline <= 0):
            raise ValueError(f"{name} has an invalid baseline")
        case = cases[name] = {
            "operation": operation,
            "format": fmt,
            "median_ms": median,
            "cv_pct": cv,
            "warning": cv > WARN_CV,
            "previous_ms": baseline,
            "change_pct": 100 * (median / baseline - 1) if baseline else None,
        }
        for metric in ("rows", "rows_per_second", "mib_per_second", "rss_mib"):
            if metric in samples[0]:
                case[metric] = statistics.median(sample[metric] for sample in samples)
    return cases


def render(report):
    def number(value, spec=",.2f"):
        return "—" if value is None else format(value, spec)

    lines = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milvus Storage · Typical</title>
<style>
body{max-width:1200px;margin:3em auto;padding:0 2%;font:15px system-ui;color:#193048}
h1{letter-spacing:-.04em;margin-bottom:.2em}p{color:#56677b}section{overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #dde4ed;padding:.7em}
th:first-child,td:first-child{text-align:left}th{background:#eff4f9}
tr:hover{background:#f6fafb}strong{color:#087464}.warn{color:#994800;background:#fff2cd}
pre{color:#992d2d;white-space:pre-wrap}
</style><body><h1>Milvus Storage · Typical</h1>""",
        f"<p>{escape(report['commit'][:12])} · {escape(report['host'])} · {report['started_utc']}</p>",
    ]
    if report.get("error"):
        lines.append(f"<h2>Run failed</h2><pre>{escape(report['error'])}</pre>")
    else:
        cases = report["cases"]
        warnings = sum(case["warning"] for case in cases.values())
        lines.append(f"<strong>{len(cases)} cases · {RUNS} processes</strong> · {warnings} with CV above {WARN_CV}%")
        baseline = report.get("baseline_commit")
        if baseline:
            lines.append(
                f"<p>Compared with {escape(baseline[:12])} · {escape(report['baseline_utc'])}. "
                "Positive changes mean higher latency.</p>"
            )
        else:
            lines.append("<p>First measurement. No previous successful run available.</p>")
        lines.append("""<section><table><thead><tr><th>Workload</th><th>Format</th><th>Median ms</th>
<th>Previous ms</th><th>Change</th><th>CV</th><th>Rows/s</th><th>MiB/s</th><th>Reader RSS Δ MiB</th>
</tr></thead><tbody>""")
        for name, case in sorted(cases.items(), key=lambda item: (item[1]["operation"], item[1]["format"])):
            cv = f'{case["cv_pct"]:.1f}%'
            if case["warning"]:
                cv = f'<b class="warn">WARN {cv}</b>'
            delta = case["change_pct"]
            change = "—" if delta is None else f"{delta:+.1f}%"
            lines.append(
                f'<tr><td title="{escape(name)}">{case["operation"]}</td><td>{case["format"]}</td>'
                f'<td>{case["median_ms"]:.3f}</td><td>{number(case["previous_ms"], ".3f")}</td><td>{change}</td>'
                f'<td>{cv}</td><td>{number(case.get("rows_per_second"), ",.0f")}</td>'
                f'<td>{number(case.get("mib_per_second"))}</td><td>{number(case.get("rss_mib"))}</td></tr>'
            )
        lines.append(
            "</tbody></table></section><p>CV is the sample standard deviation of real time divided by its mean.</p>"
        )
    return "\n".join(lines) + "</body></html>\n"


def main(output):
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": (output / "system-info.txt").read_text().splitlines()[0],
        "host": platform.node(),
        "build": os.getenv("BUILD_NUMBER"),
        "runs": 0,
        "expected_cases": len(CASES),
    }
    last_success = output / "last-success.json"
    stage = "baseline"
    try:
        baseline = os.getenv("BENCHMARK_BASELINE")
        previous = {}
        if baseline or last_success.exists():
            previous = json.loads((Path(baseline) if baseline else last_success).read_text())
            if not isinstance(previous, dict) or previous.get("error") or not isinstance(previous.get("cases"), dict):
                raise ValueError("expected a previous successful summary.json")
            # Only the current registration and samples must match today's suite.
            # The previous run may predate a new case or still contain retired ones.
            report["baseline_commit"] = previous["commit"]
            report["baseline_utc"] = previous["started_utc"]

        stage = "registration"
        names = subprocess.check_output(BENCHMARK + ["--benchmark_list_tests=true"], text=True)
        (output / "registrations.txt").write_text(names)
        check_names(names.splitlines())
        runs = []
        for i in range(1, RUNS + 1):
            stage = f"run-{i}"
            raw = output / f"{stage}.json"
            print(f"Running {len(CASES)} Typical cases ({i}/{RUNS})", flush=True)
            # A fresh allocator in each process keeps earlier RSS samples from warming up later ones.
            with (output / f"{stage}.log").open("w") as log:
                subprocess.run(
                    BENCHMARK + ["--benchmark_repetitions=1", "--benchmark_out_format=json", f"--benchmark_out={raw}"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            runs.append(measurements(json.loads(raw.read_text())["benchmarks"]))
            report["runs"] = len(runs)
        stage = "summary"
        report["cases"] = summarize(runs, previous.get("cases", {}))
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError) as error:
        report["error"] = f"{stage}: {error}"

    report["status"] = "failed" if "error" in report else "passed"
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (output / "summary.json").write_text(summary)
    (output / "summary.html").write_text(render(report), encoding="utf-8")
    if "error" in report:
        sys.exit(report["error"])
    for name, case in report["cases"].items():
        if case["warning"]:
            print(f'WARN {name} CV {case["cv_pct"]:.1f}%')
    temporary = last_success.with_suffix(".tmp")
    temporary.write_text(summary)
    temporary.replace(last_success)
    print(f"Verified {len(CASES)} cases in all {RUNS} runs. Report saved to {output / 'summary.html'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
