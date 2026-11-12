"""Export measured released-path CUDA/CPU replay records and independent audits.

This exporter reads an external workspace; historical repository tables are not
rewritten. Single-run ratios are descriptive and never treated as repeated-study
speedup estimates. Numerical and ordered-consumer gates remain separate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


FAMILIES = [("packed", "cuda"), ("factor64", "cuda"), ("factor32", "cuda"),
            ("packed_sklearn", "cpu"), ("factor64", "cpu")]
CONFIG = "second_xenium_g064"


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def affirmative(value):
    return value is True or (isinstance(value, str) and value.lower() == "true")


def finite_number(value):
    import math
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.workspace.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    audit_file = root / "results" / f"compatibility_{CONFIG}.csv"
    discrepancy_file = root / "results" / f"discrepancies_{CONFIG}.csv"
    if audit_file.is_file():
        with audit_file.open(encoding="utf8", newline="") as stream:
            audit_rows = list(csv.DictReader(stream))
    else:
        audit_rows = []
    analysis_file = root / "results" / f"analysis_{CONFIG}.json"
    analysis = read(analysis_file)
    audited_hashes = {key.replace("\\", "/"): value
                      for key, value in analysis.get("artifact_sha256", {}).items()}
    audit = {(row.get("tag"), row.get("policy")): row for row in audit_rows}
    rows, records = [], []
    for family, device in FAMILIES:
        tag = f"{CONFIG}__{family}__{device}__r0"
        worker_file = root / "runs" / tag / "result.json"
        guard_file = root / "runs" / (tag + ".process.json")
        worker, guard = read(worker_file), read(guard_file)
        worker_hash = digest(worker_file)
        identity_matches = bool(worker and worker.get("config_id") == CONFIG
                                and worker.get("family") == family
                                and worker.get("device") == device
                                and worker.get("repeat") == 0
                                and worker.get("attempt", 0) == 0)
        if worker and not identity_matches:
            raise ValueError(f"Worker identity does not match its expected artifact tag: {tag}")
        if guard and guard.get("tag") != tag:
            raise ValueError(f"Guard identity does not match its expected artifact tag: {tag}")
        audit_receipt_matches = bool(worker_hash and audited_hashes.get(f"runs/{tag}/result.json") == worker_hash)
        primary = None
        valid = (worker.get("status") == "complete" and guard.get("exit_code") == 0
                 and guard.get("cap_reason") is None
                 and guard.get("timing_valid_no_detected_suspend") is True)
        if valid:
            wall = finite_number(guard.get("process_wall_seconds"))
            diagnostic = finite_number(worker.get("diagnostic_extras_seconds"))
            if wall is not None and diagnostic is not None and wall > diagnostic:
                primary = wall - diagnostic
            else:
                valid = False
        original = audit.get((tag, "original"), {})
        shared = audit.get((tag, "certified"), {})

        def verdict(record, key):
            # A missing or stale independent audit is untested, not a failed
            # numerical result. Its raw rows remain available in the details.
            return affirmative(record[key]) if audit_receipt_matches and key in record else None

        row = {
            "tag": tag, "family": family, "device": device,
            "n": worker.get("n"), "g": worker.get("g"), "k": worker.get("k_spatial"),
            "status": worker.get("status", "artifacts_unavailable" if guard else "not_executed"),
            "runtime_error": worker.get("error"),
            "worker_identity_matches_expected": identity_matches if worker else None,
            "process_exit_code": guard.get("exit_code"),
            "timing_eligible": valid, "cap_reason": guard.get("cap_reason"),
            "timing_valid_no_detected_suspend": guard.get("timing_valid_no_detected_suspend"),
            "process_wall_seconds": guard.get("process_wall_seconds"),
            "adjusted_primary_process_seconds": primary,
            "diagnostic_extras_seconds": worker.get("diagnostic_extras_seconds"),
            "peak_host_working_set_bytes": guard.get("peak_rss_bytes"),
            "peak_host_private_commit_bytes": guard.get("peak_private_bytes"),
            "torch_primary_peak_allocated_bytes": worker.get("cuda_primary", {}).get("peak_allocated_bytes"),
            "torch_primary_peak_reserved_bytes": worker.get("cuda_primary", {}).get("peak_reserved_bytes"),
            "graph_stored_edges": worker.get("graph", {}).get("nnz"),
            "consumer_error_original": worker.get("consumer_errors", {}).get("original"),
            "consumer_error_shared": worker.get("consumer_errors", {}).get("certified"),
            "numerical_audit_available": bool(shared) and audit_receipt_matches,
            "audit_worker_receipt_matches": audit_receipt_matches,
            "original_numerical_graph_passed": verdict(original, "numerical_graph_compatibility"),
            "shared_numerical_graph_passed": verdict(shared, "numerical_graph_compatibility"),
            "original_ordered_consumer_passed": verdict(original, "consumer_rows_exactly_equal"),
            "shared_ordered_consumer_passed": verdict(shared, "consumer_rows_exactly_equal"),
            "shared_full_qualification_passed": verdict(shared, "qualified_compatibility"),
            "shared_consumer_differing_rows": shared.get("consumer_rows_differ") if audit_receipt_matches else None,
            "comparison_class": worker.get("precision", {}).get("comparison_class"),
            "baseline_tag": shared.get("baseline_tag"),
            "worker_result_sha256": worker_hash,
            "guard_receipt_sha256": digest(guard_file),
        }
        rows.append(row)
        records.append({"tag": tag, "configuration": worker.get("config"),
                        "precision": worker.get("precision"), "stages": worker.get("stages"),
                        "graph": worker.get("graph"), "save_load": worker.get("save_load"),
                        "zero_contract": worker.get("zero_contract"),
                        "original_audit": original, "shared_audit": shared})
    lookup = {row["tag"]: row for row in rows}
    for row in rows:
        baseline = lookup.get(row["baseline_tag"])
        ratio = None
        if baseline and row["timing_eligible"] and baseline["timing_eligible"]:
            ratio = baseline["adjusted_primary_process_seconds"] / row["adjusted_primary_process_seconds"]
        row["raw_single_run_baseline_over_method_ratio"] = ratio
        row["qualified_single_run_ratio"] = (ratio if baseline and row["shared_full_qualification_passed"]
                                             and baseline["shared_full_qualification_passed"] else None)
    with (out / "released_replay.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {
        "scope": "Fresh complete 74132-cell Xenium G64/k6 replay, five single-process methods; no independent biological replication.",
        "measurement": "Adjusted primary process seconds = guarded process wall minus measured diagnostics; host peaks include diagnostics. These are single-run observations, not three-repeat speedups.",
        "audit_verdict_note": "Absent or stale audit verdicts are null. Audit verdicts apply only when the independent analysis records the SHA256 of the current worker result receipt.",
        "expected_methods": len(FAMILIES), "completed_methods": sum(row["status"] == "complete" for row in rows),
        "valid_timing_methods": sum(row["timing_eligible"] for row in rows),
        "audit_policy_rows": len(audit_rows), "rows": rows, "details": records,
        "independent_analysis": analysis,
        "source_audit_csv_sha256": digest(audit_file),
        "source_discrepancies_csv_sha256": digest(discrepancy_file),
        "source_analysis_json_sha256": digest(analysis_file),
    }
    (out / "released_replay.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    if audit_file.exists():
        # The compatibility CSV uses relative artifact names; full guard commands
        # remain in the external workspace and are not copied into the report.
        (out / "released_compatibility.csv").write_bytes(audit_file.read_bytes())
    if discrepancy_file.exists():
        (out / "released_discrepancies.csv").write_bytes(discrepancy_file.read_bytes())
    print(json.dumps({key: summary[key] for key in ("expected_methods", "completed_methods", "valid_timing_methods", "audit_policy_rows")}))


if __name__ == "__main__":
    main()
