"""Count planned jobs, completed artifacts, and valid timings.

This reporting step leaves archived numerical results unchanged. A stopped
worker without result.json remains an attempted job. Numerical qualification
and timing validity are reported separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shutil

from common import workspace_path
ROOT = workspace_path()
REQUIRED = ("result.json", "contract.npz", "root_checks.npz",
            "graph_original.npz", "graph_certified.npz",
            "indices_original.npz", "indices_certified.npz")


def read_json(path, default=None):
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf8"))


def true(value):
    return value is True or str(value).lower() == "true"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def record(config_id, plan):
    jobs = {}
    for key in ("initial_planned_jobs", "scaling_remaining_jobs", "second_preferred_jobs", "fallback_jobs"):
        for job in plan.get(key, []):
            if job["config_id"] == config_id:
                jobs[job["tag"]] = job
    if not jobs:
        raise ValueError(f"No planned jobs for {config_id}")
    analysis_path = ROOT / "results" / f"analysis_{config_id}.json"
    analysis = read_json(analysis_path)
    csv_path = ROOT / "results" / f"compatibility_{config_id}.csv"
    with csv_path.open(newline="", encoding="utf8") if csv_path.exists() else __import__("contextlib").nullcontext(None) as handle:
        audits = {(row["tag"], row.get("policy")): row for row in csv.DictReader(handle)} if handle else {}
    folders = {path.name for path in (ROOT / "runs").glob(config_id + "__*") if path.is_dir()}
    process_tags = {path.name[:-len(".process.json")] for path in (ROOT / "runs").glob(config_id + "__*.process.json")}
    attempts = []
    for tag in sorted(folders | process_tags):
        directory = ROOT / "runs" / tag
        result = read_json(directory / "result.json")
        process = read_json(ROOT / "runs" / f"{tag}.process.json")
        missing = [name for name in REQUIRED if not (directory / name).is_file()]
        available = not missing
        suspension = process.get("timing_valid_no_detected_suspend") is False
        if suspension and (process.get("exit_code") != 0 or not available or result.get("status") != "complete"):
            status = "interrupted_with_system_suspend"
        elif suspension:
            status = "complete_outputs_timing_invalid_suspend"
        elif process.get("cap_reason"):
            status = "resource_or_time_limited"
        elif process and process.get("exit_code") != 0:
            status = "runtime_error"
        elif not available:
            status = "incomplete_or_running"
        elif result.get("status") == "complete":
            status = "complete"
        else:
            status = result.get("status", "unknown")
        original = audits.get((tag, "original"))
        certified = audits.get((tag, "certified"))
        attempts.append({
            "tag": tag, "preserved_directory": tag in folders,
            "attempt": int(result.get("attempt", re.search(r"__attempt(\d+)$", tag).group(1)
                                      if re.search(r"__attempt(\d+)$", tag) else 0)),
            "status": status, "worker_status": result.get("status"),
            "numerical_artifacts_available": available, "missing_artifacts": missing,
            "original_audit_available": original is not None, "certified_audit_available": certified is not None,
            "original_qualified": true(original.get("qualified_compatibility")) if original else False,
            "certified_qualified": true(certified.get("qualified_compatibility")) if certified else False,
            "original_ordered_consumer_equal_to_device_baseline": true(original.get("consumer_rows_exactly_equal")) if original else False,
            "certified_ordered_consumer_equal_to_device_baseline": true(certified.get("consumer_rows_exactly_equal")) if certified else False,
            "guard_exit_code": process.get("exit_code"), "guard_cap_reason": process.get("cap_reason"),
            "timing_valid_no_detected_suspend": process.get("timing_valid_no_detected_suspend"),
            "process_wall_seconds": process.get("process_wall_seconds"),
            "system_awake_elapsed_seconds": process.get("system_awake_elapsed_seconds"),
            "estimated_system_suspend_seconds": process.get("estimated_system_suspend_seconds"),
            "timing_usable": status == "complete" and process.get("exit_code") == 0 and true(process.get("timing_valid_no_detected_suspend")),
            "active_compute_limit_conclusion": ("Unresolved: detected suspension contributed to the wall-time cap; do not infer an active-compute runtime or resource ceiling."
                                                if suspension else "See the preserved guard record; this supplement does not estimate an unmeasured runtime."),
        })
    selected = []
    for tag, job in jobs.items():
        candidates = [item for item in attempts if item["tag"] == tag or item["tag"].startswith(tag + "__attempt")]
        latest = max(candidates, key=lambda item: (item["attempt"], item["tag"])) if candidates else None
        selected.append({"planned_tag": tag, "family": job["family"], "device": job["device"],
                         "repeat": int(job["repeat"]), "suite": job["suite"],
                         "selected_attempt_tag": latest["tag"] if latest else None,
                         "status": latest["status"] if latest else "not_attempted",
                         "numerical_artifacts_available": bool(latest and latest["numerical_artifacts_available"]),
                         "certified_audit_available": bool(latest and latest["certified_audit_available"]),
                         "certified_qualified": bool(latest and latest["certified_qualified"]),
                         "timing_usable": bool(latest and latest["timing_usable"]),
                         "preserved_attempts": [item["tag"] for item in candidates]})
    available_audited = [item for item in attempts if item["numerical_artifacts_available"] and item["certified_audit_available"]]
    summary = {
        "schema_version": 1, "config_id": config_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "planned_jobs": len(jobs), "preserved_worker_folders": len(folders),
        "recorded_attempts": len(attempts),
        "attempts_without_result_json": sum("result.json" in item["missing_artifacts"] for item in attempts),
        "attempts_with_incomplete_artifacts": sum(not item["numerical_artifacts_available"] for item in attempts),
        "available_artifact_sets": sum(item["numerical_artifacts_available"] for item in attempts),
        "available_audited_artifact_sets": len(available_audited),
        "original_analyzer_runs_analyzed": analysis.get("runs_analyzed"),
        "original_analyzer_artifact_incomplete_runs": analysis.get("artifact_incomplete_runs"),
        "available_artifacts_all_certified_qualified": bool(available_audited) and all(item["certified_qualified"] for item in available_audited),
        "all_planned_artifacts_available": bool(selected) and all(item["numerical_artifacts_available"] for item in selected),
        "all_planned_certified_audits_available": bool(selected) and all(item["certified_audit_available"] for item in selected),
        "all_planned_certified_qualified": bool(selected) and all(item["numerical_artifacts_available"] and item["certified_audit_available"] and item["certified_qualified"] for item in selected),
        "all_planned_timings_usable": bool(selected) and all(item["timing_usable"] for item in selected),
        "planned_status_counts": dict(Counter(item["status"] for item in selected)),
        "attempts": attempts, "planned_job_outcomes": selected,
        "scope_note": "Numerical qualification concerns exact ordered consumers versus a reference on the same device. It neither asserts cross-device identity nor timing validity. Missing jobs are not inferred from absence in an analyzer result glob.",
        "preservation_note": "The locked numerical analyzer, numerical result JSON, graph/consumer arrays and compatibility/discrepancy CSVs were not edited or rerun.",
        "source_sha256": {"settings/job_plan.json": digest(ROOT / "settings/job_plan.json"),
                          str(analysis_path.relative_to(ROOT)): digest(analysis_path),
                          str(csv_path.relative_to(ROOT)): digest(csv_path),
                          "scripts/record_analysis_scope.py": digest(Path(__file__))},
    }
    output = ROOT / "results" / f"analysis_scope_{config_id}.json"
    if output.exists():
        history = ROOT / "results" / "reporting_history" / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        history.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, history / output.name)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf8")
    temporary.replace(output)
    print(json.dumps({"config_id": config_id, "planned_jobs": len(jobs),
                      "available_audited": len(available_audited),
                      "incomplete_artifacts": summary["attempts_with_incomplete_artifacts"],
                      "all_planned_certified_qualified": summary["all_planned_certified_qualified"]}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config-id", action="append")
    args = parser.parse_args()
    plan = read_json(ROOT / "settings/job_plan.json")
    configs = args.config_id or [path.name[len("analysis_"):-len(".json")]
                                 for path in (ROOT / "results").glob("analysis_*.json")
                                 if not path.name.startswith(("analysis_scope_", "analysis_execution_"))
                                 and not path.name.endswith("_error.json")]
    for config_id in sorted(set(configs)):
        record(config_id, plan)


if __name__ == "__main__":
    main()
