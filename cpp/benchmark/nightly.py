"""Discover and run Typical benchmarks in fresh processes and publish Jenkins artifacts."""

import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from html import escape
from pathlib import Path

RUNS = 3
WARN_CV = 10
BENCHMARK = "./build/Release/benchmark/benchmark"
RSS_PREFIX = "Typical/OpenManyFormatReadersRSS_"


def registrations(output):
    names = [line.strip() for line in output.splitlines() if line.strip()]
    if not names or any(not name.startswith("Typical/") or name == "Typical/" for name in names):
        raise ValueError("expected a non-empty list of Typical/ benchmarks")
    duplicates = [name for name, count in Counter(names).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate registrations: {duplicates}")
    return names


def describe(record):
    # Use the registered name as the fallback for new workloads.
    name = re.sub(r"/(real_time|manual_time)$", "", record["name"][len("Typical/") :])
    fmt, separator, _ = record.get("label", "").partition("/")
    fmt = fmt.capitalize() if separator else "—"
    if name.startswith("CrtReader/") and "/crt:" in name:
        action = "Take" if "rows_per_take" in record else "Chunk"
        return f"{action} · CRT {'on' if '/crt:1/' in name else 'off'}", fmt
    if "_" + fmt in name:
        operation = name.partition("/")[0].replace("MilvusStorage_", "").replace("_" + fmt, "")
        if "reader_count" in record:
            return f"Open {record['reader_count']:,.0f} readers", fmt
        if "num_readers" in record:
            return f"Scan · {record['num_readers']:.0f} readers", fmt
        if "rows_taken" in record:
            return f"Take · {record['rows_taken']:,.0f} rows", fmt
        if operation == "Write":
            return "Write + commit", fmt
        if operation.startswith("Read_") and "threads" in record:
            threads = int(record["threads"])
            return f"Scan · {threads} thread" + ("s" if threads != 1 else ""), fmt
        if operation == "ReadProjection":
            return "Project · " + record["label"].split("/")[1], fmt
        return name, fmt
    return name, fmt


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


def measurements(records, names):
    actual = Counter(record["name"] for record in records)
    expected = Counter(names)
    if actual != expected:
        raise ValueError(f"missing {list(expected - actual)}, unexpected or duplicate {list(actual - expected)}")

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
        operation, fmt = describe(record)
        result = results[name] = {"ms": ms, "operation": operation, "format": fmt}

        # Allow timing-only benchmarks. Validate counters against the workload
        # reported by the binary, independently of the number of registrations.
        readers = re.match(r"Typical/CrtReader/.*/readers:(\d+)(?:/|$)", name)
        if readers and record.get("readers") != int(readers[1]):
            raise ValueError(f"{name} has an incorrect reader count")
        rss = re.match(r"Typical/OpenManyFormatReadersRSS_[^/]+/\d+/(\d+)/", name)
        if rss or any(key.startswith("rss_reader_delta(") for key in record):
            if rss and record.get("reader_count") != int(rss[1]):
                raise ValueError(f"{name} has an incorrect reader count")
            result["rss_mib"] = size_mib(record, "rss_reader_delta")

        expected_rows = record.get("expected_rows")
        if expected_rows is not None or "rows/s" in record:
            rate = record.get("rows/s", 0)
            rows = rate * ms / 1000
            if (
                not math.isfinite(rows)
                or rows <= 0
                or (expected_rows is not None and not math.isclose(rows, expected_rows))
            ):
                raise ValueError(f"{name} reported {rows} rows per iteration")
            result["rows"] = round(rows)
            result["rows_per_second"] = rate
        if expected_rows is not None or any(key.startswith("throughput(") for key in record):
            result["mib_per_second"] = size_mib(record, "throughput", rate=True)
        if (
            "vector_bytes_per_row" in record
            and result["mib_per_second"] * 1024**2 < result["rows_per_second"] * record["vector_bytes_per_row"]
        ):
            raise ValueError(f"{name} throughput omits vector data")
    return results


def summarize(runs, previous):
    if len(runs) != RUNS:
        raise ValueError(f"expected {RUNS} runs, got {len(runs)}")
    cases = {}
    for name in runs[0]:
        samples = [run[name] for run in runs]
        if any(sample.keys() != samples[0].keys() for sample in samples):
            raise ValueError(f"{name} reported different metrics across runs")
        if len({sample.get("rows") for sample in samples}) != 1:
            raise ValueError(f"{name} processed different row counts across runs")
        times = [sample["ms"] for sample in samples]
        median = statistics.median(times)
        cv = 100 * statistics.stdev(times) / statistics.mean(times)
        baseline = previous[name]["median_ms"] if name in previous else None
        if baseline is not None and (not math.isfinite(baseline) or baseline <= 0):
            raise ValueError(f"{name} has an invalid baseline")
        case = cases[name] = {
            "operation": samples[0]["operation"],
            "format": samples[0]["format"],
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


def latency_change(delta):
    if delta is None:
        return None
    icon = "⚪" if abs(delta) < 1 else "🟢" if delta < 0 else "🔴"
    return f"{icon} {delta:+.1f}%"


def render_feishu(report):
    # Only produce text. The sender owns credentials, links and recipient selection.
    payload = {key: report[key] for key in ("commit", "build", "status")}
    if report["status"] != "passed":
        return {**payload, "lines": ["测试失败，请查看完整报告中的失败阶段和用例。"]}

    cases = report["cases"]
    warnings = sum(case["warning"] for case in cases.values())
    lines = [f"{len(cases)} 项通过 · {report['runs']} 轮 · {warnings} 项波动告警"]
    if report.get("baseline_commit"):
        lines.append(f"耗时基线 {report['baseline_commit'][:12]}（负值更快，正值更慢）")
    for name, case in cases.items():
        change = latency_change(case.get("change_pct")) or "无基线"
        warning = " ⚠️" if case["warning"] else ""
        lines.append(f"{name}\n{case['median_ms']:.3f} ms · {change} · CV {case['cv_pct']:.1f}%{warning}")
    return {**payload, "lines": lines}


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
                "Positive values mean higher latency.</p>"
            )
        else:
            lines.append("<p>First measurement. No previous successful run available.</p>")
        lines.append("""<section><table><thead><tr><th>Workload</th><th>Format</th><th>Median ms</th>
<th>Previous ms</th><th>Latency vs baseline</th><th>CV</th><th>Rows/s</th><th>MiB/s</th><th>Reader RSS Δ MiB</th>
</tr></thead><tbody>""")
        for name, case in sorted(cases.items(), key=lambda item: (item[1]["operation"], item[1]["format"])):
            cv = f'{case["cv_pct"]:.1f}%'
            if case["warning"]:
                cv = f'<b class="warn">WARN {cv}</b>'
            change = latency_change(case["change_pct"]) or "—"
            lines.append(
                f'<tr><td title="{escape(name)}">{escape(case["operation"])}</td><td>{escape(case["format"])}</td>'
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
        "expected_cases": 0,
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
        listing = subprocess.check_output(
            [BENCHMARK, "--benchmark_filter=^Typical/", "--benchmark_list_tests=true"], text=True
        )
        (output / "registrations.txt").write_text(listing)
        names = registrations(listing)
        report["expected_cases"] = len(names)
        # Each RSS sample needs a fresh allocator, including within a single round.
        ordinary = [name for name in names if not name.startswith(RSS_PREFIX)]
        groups = [ordinary] if ordinary else []
        groups.extend([name] for name in names if name.startswith(RSS_PREFIX))
        runs = []
        for i in range(1, RUNS + 1):
            stage = f"run-{i}"
            print(f"Running {len(names)} Typical cases ({i}/{RUNS})", flush=True)
            run = {}
            records = {}
            with tempfile.TemporaryDirectory(dir=output) as tmp, (output / f"{stage}.log").open("w") as log:
                for index, group in enumerate(groups):
                    pattern = "^(" + "|".join(map(re.escape, group)) + ")$"
                    raw = Path(tmp) / f"{index}.json"
                    subprocess.run(
                        [
                            BENCHMARK,
                            f"--benchmark_filter={pattern}",
                            "--benchmark_repetitions=1",
                            "--benchmark_out_format=json",
                            f"--benchmark_out={raw}",
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                    part = json.loads(raw.read_text())
                    if index == 0:
                        merged = part
                    run.update(measurements(part["benchmarks"], group))
                    records.update((record["name"], record) for record in part["benchmarks"])
            merged["benchmarks"] = [records[name] for name in names]
            (output / f"{stage}.json").write_text(json.dumps(merged, indent=2) + "\n")
            runs.append({name: run[name] for name in names})
            report["runs"] = len(runs)
        stage = "summary"
        report["cases"] = summarize(runs, previous.get("cases", {}))
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError) as error:
        report["error"] = f"{stage}: {error}"

    report["status"] = "failed" if "error" in report else "passed"
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (output / "summary.json").write_text(summary)
    (output / "summary.html").write_text(render(report), encoding="utf-8")
    (output / "summary.feishu.json").write_text(
        json.dumps(render_feishu(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if "error" in report:
        sys.exit(report["error"])
    for name, case in report["cases"].items():
        if case["warning"]:
            print(f'WARN {name} CV {case["cv_pct"]:.1f}%')
    temporary = last_success.with_suffix(".tmp")
    temporary.write_text(summary)
    temporary.replace(last_success)
    print(f"Verified {len(names)} cases in all {RUNS} runs. Report saved to {output / 'summary.html'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
