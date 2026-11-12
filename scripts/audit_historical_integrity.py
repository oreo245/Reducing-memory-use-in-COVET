"""Independently join published historical tables to preserved raw receipts.

This standard-library audit checks recorded evidence, not numerical arrays or
the scientific oracle itself. Supply the original external October workspace;
the repository intentionally does not distribute its molecular data/graphs.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def audit(repo: Path, archive: Path) -> dict:
    checks: collections.Counter[str] = collections.Counter()
    errors: list[str] = []
    files: dict[str, dict] = {}

    def check(category: str, condition: bool, label: str) -> None:
        checks[category] += 1
        if not condition:
            errors.append(f"{category}: {label}")

    def same_number(category: str, value: str | float, expected: float, label: str) -> None:
        check(category, math.isclose(float(value), expected, rel_tol=1e-12, abs_tol=1e-9), label)

    def source(path: Path, scope: str) -> None:
        base = repo if scope == "repository" else archive
        key = f"{scope}/{path.relative_to(base).as_posix()}"
        files[key] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

    runs_path = repo / "results/scaling_runs.csv"
    summary_path = repo / "results/scaling_summary.csv"
    compatibility_path = repo / "results/scaling_compatibility.csv"
    for path in (runs_path, summary_path, compatibility_path):
        source(path, "repository")
    runs = read_csv(runs_path)
    summaries = read_csv(summary_path)
    compatibility = read_csv(compatibility_path)
    check("counts", len(runs) == 201, "201 scaling workers")
    check("counts", len(summaries) == 54, "54 paired comparisons")
    check("counts", len(compatibility) == 402, "402 original/shared policy checks")
    check("counts", len({r["tag"] for r in runs}) == len(runs), "unique worker tags")
    check("counts", collections.Counter(r["family"] for r in runs) == {
        "packed": 60, "factor64": 60, "factor32": 60,
        "packed_sklearn": 9, "native_full": 12,
    }, "method counts")

    for row in runs:
        tag = row["tag"]
        result_path = archive / row["result_path"]
        guard_path = archive / row["process_record_path"]
        source(result_path, "archive")
        source(guard_path, "archive")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        guard = json.loads(guard_path.read_text(encoding="utf-8"))
        for field in ("config_id", "family", "device", "repeat", "n", "g",
                      "k_spatial", "k_env", "k_top", "policy", "status"):
            check("worker_identity", row[field] == str(result[field]), f"{tag}/{field}")
        for field in ("complete_worker_seconds_before_report", "diagnostic_extras_seconds",
                      "remaining_worker_overhead_seconds", "complete_primary_seconds",
                      "compute_primary_seconds"):
            same_number("worker_timings", row[field], result[field], f"{tag}/{field}")
        for field in ("process_wall_seconds", "peak_rss_bytes", "peak_private_bytes",
                      "timing_valid_no_detected_suspend"):
            check("guard_values", row[field] == str(guard[field]), f"{tag}/{field}")
        same_number("adjusted_time", row["complete_primary_process_seconds"],
                    guard["process_wall_seconds"] - result["diagnostic_extras_seconds"], tag)
        check("timing_eligibility", result["status"] == "complete"
              and guard["exit_code"] == 0 and not guard.get("cap_reason")
              and guard["timing_valid_no_detected_suspend"] is True
              and row["timing_eligible_for_comparison"] == "True", tag)

    raw_compatibility: dict[tuple[str, str], dict[str, str]] = {}
    for config_id in sorted({r["config_id"] for r in runs}):
        path = archive / "results" / f"compatibility_{config_id}.csv"
        source(path, "archive")
        for row in read_csv(path):
            key = (row["tag"], row["policy"])
            check("compatibility_identity", key not in raw_compatibility, str(key))
            raw_compatibility[key] = row
    for row in compatibility:
        key = (row["tag"], row["policy"])
        expected = raw_compatibility[key]
        check("compatibility_schema", set(row) == set(expected) | {"source_file"}, str(key))
        for field, value in expected.items():
            check("compatibility_values", row[field] == value, f"{key}/{field}")
    by_policy = {(r["tag"], r["policy"]): r for r in compatibility}

    for row in summaries:
        label = "/".join(row[k] for k in
                         ("config_id", "device", "baseline_family", "compact_family"))
        paired: dict[str, list[dict[str, str]]] = {}
        for role, family in (("baseline", row["baseline_family"]),
                             ("compact", row["compact_family"])):
            selected = [r for r in runs if r["config_id"] == row["config_id"]
                        and r["device"] == row["device"] and r["family"] == family]
            selected.sort(key=lambda r: int(r["repeat"]))
            paired[role] = selected
            check("summary_repetitions", [r["repeat"] for r in selected] == ["0", "1", "2"],
                  f"{label}/{role}")
            for column, value in row.items():
                if not column.startswith(role + "_") or not value:
                    continue
                for suffix, reducer in (("_median", statistics.median), ("_min", min), ("_max", max)):
                    if not column.endswith(suffix):
                        continue
                    field = column[len(role) + 1:-len(suffix)]
                    if field in selected[0] and all(r[field] for r in selected):
                        same_number("summary_statistics", value,
                                    reducer(float(r[field]) for r in selected), f"{label}/{column}")
        all_tags = [r["tag"] for rs in paired.values() for r in rs]
        certified_ok = all(by_policy[tag, "certified"]["qualified_compatibility"] == "True"
                           for tag in all_tags)
        original_ok = all(by_policy[tag, "original"]["qualified_compatibility"] == "True"
                          for tag in all_tags)
        check("summary_qualification", (row["all_three_pairs_certified_compatible"] == "True")
              == certified_ok, label)
        check("summary_qualification", (row["original_policy_all_pairs_qualified"] == "True")
              == original_ok, label)
        check("summary_qualification", bool(row["qualified_complete_speedup"]) == certified_ok, label)
        ratio = (statistics.median(float(r["complete_primary_process_seconds"])
                                   for r in paired["baseline"])
                 / statistics.median(float(r["complete_primary_process_seconds"])
                                     for r in paired["compact"]))
        same_number("summary_ratio", row["raw_complete_speedup"], ratio, label)
        if certified_ok:
            same_number("summary_ratio", row["qualified_complete_speedup"], ratio, label)

    qualified = [r for r in summaries if r["qualified_complete_speedup"]]
    headlines = {
        "scaling_workers": len(runs),
        "policy_numerical_checks": len(compatibility),
        "numerical_checks_passed": sum(r["numerical_graph_compatibility"] == "True"
                                       for r in compatibility),
        "paired_comparisons": len(summaries),
        "qualified_comparisons": len(qualified),
        "qualified_faster": sum(float(r["qualified_complete_speedup"]) > 1 for r in qualified),
        "qualified_slower": sum(float(r["qualified_complete_speedup"]) < 1 for r in qualified),
        "original_policy_qualified_comparisons": sum(
            r["original_policy_all_pairs_qualified"] == "True" for r in summaries),
    }
    for key, expected in {"numerical_checks_passed": 402, "qualified_comparisons": 44,
                          "qualified_faster": 39, "qualified_slower": 5,
                          "original_policy_qualified_comparisons": 24}.items():
        check("headlines", headlines[key] == expected, key)
    return {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "Independent historical CSV/raw receipt join and descriptive arithmetic; no numerical rerun",
        "passed": not errors,
        "checks": dict(checks),
        "headlines": headlines,
        "errors": errors,
        "source_files": files,
        "limits": [
            "The raw archive is supplied separately and identified by relative-path SHA256 receipts.",
            "This checks preserved values and qualification arithmetic, not original hardware timing or numerical oracles.",
            "Neighbor identity, molecular measurements, and every dense root are not independently recomputed here.",
            "Results apply to the October scaling study; November workers have separate audits.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True,
                        help="Original validation_scaling_2026-10-05 workspace")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True, help="New JSON receipt path")
    args = parser.parse_args()
    report = audit(args.repo.resolve(), args.archive.resolve())
    report["auditor_sha256"] = sha256(Path(__file__).resolve())
    report["command_template"] = (
        "python scripts/audit_historical_integrity.py --archive /path/to/validation_scaling_2026-10-05 "
        "--output /new/path/historical_audit.json"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"passed": report["passed"], "checks": sum(report["checks"].values()),
                      "headlines": report["headlines"], "errors": report["errors"][:20]}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
