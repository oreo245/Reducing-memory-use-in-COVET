"""Aggregate the archived job plan without importing numerical libraries.

No historical timing block is pooled. Missing workers, failed consumers, and
missing compatibility audits remain explicit. Complete speedups use guarded
process wall time minus separately timed diagnostic extras, retaining launch,
report, and interpreter-exit overhead in the derived primary boundary.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

from common import workspace_path
ROOT = workspace_path()
POLICY = "certified_identical_centered_outer_terms_v1"
DISCREPANCY_FIELDS = [
    "config_id", "tag", "baseline_tag", "policy", "kind", "classification",
    "query_id", "query_cell_id", "query_source_row", "neighbor_id",
    "neighbor_cell_id", "baseline_stored", "method_stored", "baseline_weight",
    "method_weight", "baseline_selected", "method_selected", "independent_distance",
    "exact_cutoff_distance", "fixed_error_bound", "certificate_equal", "evidence",
    "source_file", "original_classification", "original_evidence", "refined_classification",
    "consumer_refinement_available", "consumer_discrepancy_type", "baseline_rank", "method_rank",
    "is_membership_disagreement", "is_order_change", "is_unchanged_context", "refinement_rationale",
    "refinement_source_file",
]
REFINEMENT_KEYS = ("config_id", "tag", "baseline_tag", "policy", "kind", "query_id", "neighbor_id")
STAGES = [
    "imports_and_module_load_seconds", "cuda_initialization_seconds",
    "input_selection_and_log_layer_seconds", "representation_construction_seconds",
    "graph_search_remap_metadata_seconds", "equality_rule_seconds",
    "released_consumer_and_target_indexing_seconds",
    "primary_graph_metadata_serialization_seconds", "cleanup_seconds",
]
MEASUREMENTS = [
    "complete_primary_process_seconds", "complete_primary_seconds",
    "compute_primary_seconds", "process_wall_seconds",
    "complete_worker_seconds_before_report", "diagnostic_extras_seconds",
    "startup_report_exit_residual_seconds", "remaining_worker_overhead_seconds",
    "peak_rss_bytes", "peak_private_bytes", "peak_windows_pagefile_commit_bytes",
    "torch_primary_peak_allocated_bytes", "torch_primary_peak_reserved_bytes",
    "torch_full_worker_peak_allocated_bytes", "torch_full_worker_peak_reserved_bytes",
    "gpu_device_used_before_bytes", "gpu_device_peak_used_bytes",
    "primary_saved_artifact_bytes", "primary_saved_graph_bytes", "representation_bytes",
    "array_unique_live_ref_and_representation_numpy_bytes_after_graph",
    *["stage_" + name for name in STAGES],
]


def read_json(path, default=None):
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf8"))


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def number(value):
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def is_true(value):
    return value is True or (isinstance(value, str) and value.lower() == "true")


def suspension_detected(record):
    flag = record.get("timing_valid_no_detected_suspend")
    elapsed = number(record.get("estimated_system_suspend_seconds"))
    return (flag is False or (isinstance(flag, str) and flag.lower() == "false")
            or (elapsed is not None and elapsed >= 2))


def timing_exclusion_reason(row):
    """One conservative gate for every timing median and ratio."""
    reasons = []
    if row.get("status") != "complete":
        reasons.append("worker status is " + str(row.get("status")))
    if not is_true(row.get("timing_valid_no_detected_suspend")):
        reasons.append("guard timing validity is not affirmative")
    if suspension_detected(row):
        reasons.append("detected system suspension invalidates elapsed timing")
    if row.get("process_exit_code") not in (None, 0, "0"):
        reasons.append("nonzero guarded process exit")
    for field in ["complete_primary_process_seconds", "complete_primary_seconds",
                  "compute_primary_seconds", "process_wall_seconds"]:
        value = number(row.get(field))
        if value is None or value <= 0:
            reasons.append("missing/nonpositive " + field)
    return "; ".join(reasons) if reasons else None


def safe_ratio(left, right):
    left, right = number(left), number(right)
    return left / right if left is not None and right is not None and right > 0 else None


def summarize(values):
    values = [value for value in (number(item) for item in values) if value is not None]
    if not values:
        return {"median": None, "min": None, "max": None}
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def fields_for(rows, initial=()):
    return list(dict.fromkeys([*initial, *[key for row in rows for key in row]]))


def write_csv(path, rows, fields):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def precision_class(baseline, compact):
    if compact == "factor64":
        return "native_configured_task_different_search_precision"
    if baseline == "packed_sklearn":
        return "float32_representation_control_sklearn_accumulation_library_dependent"
    return "matched_nominal_float32_representation_search_with_compact_QR_fallback"


def refine_discrepancies(records, refinements):
    """Add consumer labels without dropping or changing frozen observations."""
    key = lambda row: tuple(str(row.get(field, "")) for field in REFINEMENT_KEYS)
    indexed = {key(row): row for row in refinements}
    if len(indexed) != len(refinements):
        raise ValueError("Duplicate consumer refinement keys")
    used = set()
    for row in records:
        row["original_classification"] = row.get("classification", "")
        row["original_evidence"] = row.get("evidence", "")
        item = indexed.get(key(row)) if row.get("kind") == "consumer_selection" else None
        row["consumer_refinement_available"] = item is not None
        if item is None:
            continue
        if row["original_classification"] != item.get("original_classification"):
            raise ValueError("Consumer refinement does not match frozen classification: " + repr(key(row)))
        used.add(key(row))
        row["refined_classification"] = item["refined_classification"]
        row["classification"] = item["refined_classification"]
        for field in ["consumer_discrepancy_type", "baseline_rank", "method_rank", "is_membership_disagreement",
                      "is_order_change", "is_unchanged_context"]:
            row[field] = item.get(field, "")
        row["refinement_rationale"] = item.get("rationale", "")
        row["refinement_source_file"] = "results/consumer_record_refinements.csv"
        row["evidence"] = row["original_evidence"] + ("\n" if row["original_evidence"] else "") + "Reporting refinement: " + row["refinement_rationale"]
    return {"refinement_input_records": len(refinements), "refinement_matched_records": len(used),
            "refinement_unmatched_input_records": len(indexed.keys() - used),
            "consumer_context_records": sum(is_true(row.get("is_unchanged_context")) for row in records),
            "consumer_membership_disagreement_records": sum(is_true(row.get("is_membership_disagreement")) for row in records),
            "consumer_order_change_records": sum(is_true(row.get("is_order_change")) for row in records),
            "consumer_records_without_refinement": sum(row.get("kind") == "consumer_selection" and not row["consumer_refinement_available"] for row in records),
            "interpretation": "Counts refer to logged observations, not unique cells. Unchanged context is not an individual membership/order disagreement. Membership and order fields are separate and may overlap. Strict ordered-array qualification is unchanged."}


def comparison_rows(runs):
    """Return every planned reference-vs-factor comparison, not just winners."""
    grouped = defaultdict(dict)
    for row in runs:
        grouped[(row["config_id"], row["device"])].setdefault(row["family"], {})[int(row["repeat"])] = row
    output = []
    for (config_id, device), methods in sorted(grouped.items()):
        baseline_families = sorted(set(methods) & {"packed", "packed_sklearn", "native_full"})
        for baseline in baseline_families:
            for compact in sorted(set(methods) & {"factor64", "factor32"}):
                expected = [0, 1, 2]
                left, right = methods[baseline], methods[compact]
                complete = [rep for rep in expected if rep in left and rep in right
                            and timing_exclusion_reason(left[rep]) is None
                            and timing_exclusion_reason(right[rep]) is None]
                all_three = complete == expected
                qualified = all_three and all(
                    is_true(side[rep].get("certified_qualified_compatibility"))
                    and is_true(side[rep].get("certified_consumer_rows_exactly_equal"))
                    for side in [left, right] for rep in expected)
                first = next(iter(left.values()))
                row = {"config_id": config_id, "device": device, "n": first["n"],
                       "g": first["g"], "k_spatial": first["k_spatial"],
                       "k_env": first["k_env"], "k_top": first["k_top"], "policy": POLICY,
                       "baseline_family": baseline, "compact_family": compact,
                       "precision_comparison_class": precision_class(baseline, compact),
                       "planned_paired_repetitions": 3, "complete_valid_paired_repetitions": len(complete),
                       "all_three_paired_repetitions_complete": all_three,
                       "all_three_pairs_certified_compatible": bool(qualified),
                       "original_policy_all_pairs_exact_consumer_equal": (all_three and all(
                           is_true(side[rep].get("original_consumer_rows_exactly_equal"))
                           for side in [left, right] for rep in expected)),
                       "original_policy_all_pairs_qualified": (all_three and all(
                           is_true(side[rep].get("original_qualified_compatibility"))
                           for side in [left, right] for rep in expected)),
                       "status": ("qualified" if qualified else "unqualified_compatibility" if all_three
                                  else "incomplete_or_invalid_paired_repetitions"),
                       "missing_or_invalid_repetitions": json.dumps([rep for rep in expected if rep not in complete]),
                       "baseline_statuses": json.dumps({rep: left.get(rep, {}).get("status", "not_planned") for rep in expected}),
                       "compact_statuses": json.dumps({rep: right.get(rep, {}).get("status", "not_planned") for rep in expected}),
                       "host_memory_scope": "whole guarded process including diagnostic originals and bounded validation/sidecar work",
                       "complete_cost_definition": "guard process wall seconds minus measured diagnostic extras; includes interpreter launch/report/exit",
                       }
                # Compare medians only when all three paired runs are valid.
                # Keep individual measurements in scaling_runs.
                for metric in MEASUREMENTS:
                    for label, side in [("baseline", left), ("compact", right)]:
                        values = [side[rep].get(metric) for rep in expected] if all_three else []
                        stats = summarize(values) if all(number(value) is not None for value in values) else summarize([])
                        for statistic, value in stats.items():
                            row[f"{label}_{metric}_{statistic}"] = value
                for name, metric in [("complete", "complete_primary_process_seconds"),
                                     ("worker_primary", "complete_primary_seconds"),
                                     ("compute", "compute_primary_seconds"),
                                     ("full_process", "process_wall_seconds")]:
                    ratio = safe_ratio(row[f"baseline_{metric}_median"], row[f"compact_{metric}_median"])
                    row[f"raw_{name}_speedup"] = ratio
                    row[f"qualified_{name}_speedup"] = ratio if qualified else None
                    ratios = [safe_ratio(left[rep].get(metric), right[rep].get(metric)) for rep in expected] if all_three else []
                    for statistic, value in summarize(ratios).items():
                        row[f"paired_{name}_ratio_{statistic}"] = value
                for label, metric in [("rss", "peak_rss_bytes"), ("private", "peak_private_bytes"),
                                      ("torch_allocated", "torch_primary_peak_allocated_bytes"),
                                      ("torch_reserved", "torch_primary_peak_reserved_bytes"),
                                      ("representation", "representation_bytes")]:
                    base_value = row[f"baseline_{metric}_median"]
                    compact_value = row[f"compact_{metric}_median"]
                    row[f"raw_{label}_ratio_baseline_over_compact"] = safe_ratio(base_value, compact_value)
                    row[f"qualified_{label}_ratio_baseline_over_compact"] = (safe_ratio(base_value, compact_value) if qualified else None)
                    row[f"{label}_bytes_saved_by_compact"] = (base_value-compact_value
                                                               if base_value is not None and compact_value is not None else None)
                ratio = row["raw_complete_speedup"]
                row["compact_complete_runtime_reduction_percent"] = (100*(1-1/ratio) if ratio and ratio > 0 else None)
                row["runtime_direction_descriptive"] = ("unavailable" if ratio is None else
                                                         "compact_faster" if ratio > 1 else
                                                         "compact_slower" if ratio < 1 else "equal")
                output.append(row)
    # Best baseline is identified among qualified alternatives within one
    # configuration/device/factor comparison; all alternatives stay in the CSV.
    by_comparison = defaultdict(list)
    for row in output:
        by_comparison[(row["config_id"], row["device"], row["compact_family"])].append(row)
    for rows in by_comparison.values():
        qualified = [row for row in rows if row["all_three_pairs_certified_compatible"]]
        best = min(qualified, key=lambda row: row["baseline_complete_primary_process_seconds_median"]) if qualified else None
        for row in rows:
            row["best_qualified_baseline_descriptive"] = best["baseline_family"] if best else None
            row["is_best_qualified_baseline_descriptive"] = row is best
            row["baseline_selection_note"] = "Descriptive minimum among all measured compatible baseline medians; not a preselected causal engine ranking."
    return output


def aggregate():
    plan = read_json(ROOT / "settings/job_plan.json")
    configs = {row["id"]: row for row in read_json(ROOT / "settings/configurations.json")["configurations"]}
    jobs = []
    for key in ["initial_planned_jobs", "scaling_remaining_jobs", "second_preferred_jobs", "fallback_jobs"]:
        jobs.extend(plan.get(key, []))
    jobs = list({job["tag"]: job for job in jobs}.values())
    estimates = {(row["config_id"], row["family"], row["device"]): row
                 for row in read_csv(ROOT / "settings/resource_estimates.csv")}
    compatibility, discrepancy_rows = [], []
    for path in sorted((ROOT / "results").glob("compatibility_*.csv")):
        for row in read_csv(path):
            row["source_file"] = str(path.relative_to(ROOT))
            compatibility.append(row)
    for path in sorted((ROOT / "results").glob("discrepancies_*.csv")):
        for row in read_csv(path):
            row["source_file"] = str(path.relative_to(ROOT))
            discrepancy_rows.append(row)
    refinement_rows = read_csv(ROOT / "results/consumer_record_refinements.csv")
    refinement_stats = refine_discrepancies(discrepancy_rows, refinement_rows)
    consumer_details = read_csv(ROOT / "results/consumer_discrepancy_details.csv")
    analyzed = {(row["tag"], row.get("policy")): row for row in compatibility}
    candidates = defaultdict(list)
    for path in sorted((ROOT / "runs").glob("*/result.json")):
        data = read_json(path)
        if {"config_id", "family", "device", "repeat"}.issubset(data):
            key = (data["config_id"], data["family"], data["device"], int(data["repeat"]))
            candidates[key].append((int(data.get("attempt", 0)), path.parent.name, data))
    rows, attempts = [], []
    for index, job in enumerate(jobs):
        config = configs[job["config_id"]]
        key = (job["config_id"], job["family"], job["device"], int(job["repeat"]))
        found = sorted(candidates.get(key, []), key=lambda item: (item[0], item[1]))
        # Latest explicit attempt, not fastest/best outcome. Earlier attempts
        # stay listed in scaling_attempts.csv and are never silently pooled.
        attempt, tag, result = found[-1] if found else (0, job["tag"], {})
        process = read_json(ROOT / "runs" / f"{tag}.process.json")
        not_run = read_json(ROOT / "runs" / f"{job['tag']}.not_run.json")
        row = {"planned_order": index, "evidence_block": ROOT.name, "suite": job["suite"],
               "config_id": job["config_id"], "family": job["family"], "device": job["device"],
               "repeat": int(job["repeat"]), "planned_tag": job["tag"], "tag": tag,
               "attempt": attempt, "recorded_attempts": len(found) if found else int(bool(process)),
               "n": config["n"], "g": config["g"], "k_spatial": config["k"],
               "k_env": config.get("k_env", 30), "k_top": config.get("k_top", 5), "policy": POLICY,
               "process_exit_code": process.get("exit_code"), "cap_reason": process.get("cap_reason"),
               "error": result.get("error"), "worker_status": result.get("status"),
               "timing_valid_no_detected_suspend": process.get("timing_valid_no_detected_suspend"),
               "consumer_error_original": result.get("consumer_errors", {}).get("original"),
               "consumer_error_certified": result.get("consumer_errors", {}).get("certified"),
               "result_path": str(Path("runs") / tag / "result.json") if result else None,
               "process_record_path": str(Path("runs") / f"{tag}.process.json") if process else None,
               "command": json.dumps(process.get("command")) if process else None,
               "cpu_affinity": json.dumps(result.get("cpu_affinity")) if result else None,
               "torch_threads": result.get("torch_threads"),
               "tf32_matmul": result.get("tf32_matmul"), "tf32_cudnn": result.get("tf32_cudnn"),
               "host_memory_measurement_scope": result.get("host_memory_measurement_scope"),
               "gpu_memory_attribution": process.get("gpu_memory_attribution"),
               "conditional_fallback": job["suite"] == "second_merfish",
               "system_awake_elapsed_seconds": process.get("system_awake_elapsed_seconds"),
               "suspension_detected": suspension_detected(process),
               "guard_abort_interpretation": None,
               }
        if not_run:
            row["status"] = "resource_limited_not_run"
            row["error"] = not_run.get("reason", "Frozen resource estimate exceeds declared budget")
        elif process.get("cap_reason"):
            if suspension_detected(process):
                row["status"] = "interrupted_with_system_suspend"
                row["guard_abort_interpretation"] = (
                    "Wall-clock guard abort with detected system suspension; not proof that active "
                    "computation exceeded the 30-minute budget. The system-awake interval is not CPU execution time.")
            else:
                row["status"] = "resource_or_time_limited"
        elif process and process.get("exit_code") != 0:
            row["status"] = "runtime_error"
        elif result and not process:
            row["status"] = "awaiting_process_record"
        elif result.get("status") == "complete" and process.get("exit_code") == 0:
            row["status"] = "timing_invalid_suspend" if suspension_detected(process) else "complete"
        elif result:
            row["status"] = result.get("status", "incomplete_result")
        elif process or (ROOT / "runs" / tag).exists():
            row["status"] = "artifacts_unavailable_or_worker_running"
        else:
            row["status"] = "conditional_not_run" if row["conditional_fallback"] else "not_run"
        for name in ["fixture_path", "row_indices", "gene_indices", "root_ids", "pairs", "observed_ids"]:
            row[name + "_file" if name != "fixture_path" else name] = config[name]
        for name, value in result.get("precision", {}).items():
            row["precision_" + name] = value
        for name in ["complete_primary_seconds", "compute_primary_seconds", "complete_worker_seconds_before_report",
                     "diagnostic_extras_seconds", "remaining_worker_overhead_seconds",
                     "primary_saved_artifact_bytes", "primary_saved_graph_bytes"]:
            row[name] = result.get(name)
        for name in ["process_wall_seconds", "peak_rss_bytes", "peak_private_bytes",
                     "peak_windows_pagefile_commit_bytes", "gpu_device_used_before_bytes",
                     "gpu_device_peak_used_bytes", "estimated_system_suspend_seconds"]:
            row[name] = process.get(name)
        wall, diag = number(row.get("process_wall_seconds")), number(row.get("diagnostic_extras_seconds"))
        worker = number(row.get("complete_worker_seconds_before_report"))
        row["complete_primary_process_seconds"] = wall-diag if wall is not None and diag is not None else None
        row["startup_report_exit_residual_seconds"] = wall-worker if wall is not None and worker is not None else None
        for block, prefix in [("cuda_primary", "torch_primary_"), ("cuda_full_worker", "torch_full_worker_")]:
            for name in ["peak_allocated_bytes", "peak_reserved_bytes"]:
                row[prefix + name] = result.get(block, {}).get(name)
        for block, prefix in [("stages", "stage_"), ("diagnostics", "diagnostic_"),
                              ("nested_stage_seconds", "nested_"), ("arrays", "array_"),
                              ("compact_construction_substages", "compact_construction_"),
                              ("compact_graph_substages", "compact_graph_")]:
            for name, value in result.get(block, {}).items():
                row[prefix + name.replace("::", "__")] = json.dumps(value) if isinstance(value, (list, dict)) else value
        row["representation_bytes"] = result.get("arrays", {}).get("factor_bytes") if job["family"].startswith("factor") else result.get("arrays", {}).get("feature_work_array_bytes")
        estimate = estimates.get((job["config_id"], job["family"], job["device"]), {})
        for name in ["estimated_host_bytes", "estimated_cuda_bytes", "estimate_seconds_central", "estimate_seconds_upper"]:
            row[name] = number(estimate.get(name))
        for policy in ["original", "certified"]:
            audit = analyzed.get((tag, policy))
            row[policy + "_analysis_available"] = audit is not None
            for name in ["qualified_compatibility", "consumer_rows_exactly_equal", "consumer_rows_differ",
                         "numerical_graph_compatibility", "reference_contract_passed", "fixed_sample_selection_identical",
                         "saved_consumer_replay_passed", "neighbor_metadata_passed", "sidecar_exact_access_passed",
                         "worker_graph_roundtrip_passed", "baseline_validation_passed", "baseline_tag",
                         "support_symmetric_difference", "graph_max_tolerance_ratio", "pair_max_tolerance_ratio",
                         "root_max_relative_error", "meaningful_boundary_substitutions"]:
                row[policy + "_" + name] = audit.get(name) if audit else None
        row["timing_exclusion_reason"] = timing_exclusion_reason(row)
        row["timing_eligible_for_comparison"] = row["timing_exclusion_reason"] is None
        rows.append(row)
        for old_attempt, old_tag, old_result in found:
            old_process = read_json(ROOT / "runs" / f"{old_tag}.process.json")
            attempts.append({"config_id": job["config_id"], "suite": job["suite"], "family": job["family"], "device": job["device"],
                             "repeat": job["repeat"], "attempt": old_attempt, "tag": old_tag,
                             "selected_for_planned_row": old_tag == tag, "worker_status": old_result.get("status"),
                             "process_exit_code": old_process.get("exit_code"), "cap_reason": old_process.get("cap_reason"),
                             "result_path": str(Path("runs") / old_tag / "result.json")})
        if not found and process:
            # A guard-killed process may never write result.json. It is still
            # an executed attempt, not an unexecuted plan or a missing result
            # that can disappear from the attempt inventory.
            attempts.append({"config_id": job["config_id"], "suite": job["suite"],
                             "family": job["family"], "device": job["device"],
                             "repeat": job["repeat"], "attempt": attempt, "tag": tag,
                             "selected_for_planned_row": True, "worker_status": "artifacts_unavailable",
                             "process_exit_code": process.get("exit_code"), "cap_reason": process.get("cap_reason"),
                             "result_path": None})
    scaling = [row for row in rows if row["suite"] == "scaling"]
    if len(scaling) != int(plan["primary_scaling_workers"]):
        raise ValueError("Frozen scaling job count was not preserved")
    comparisons = comparison_rows(scaling)
    scaling_ids = {row["config_id"] for row in scaling}
    scaling_compatibility = [row for row in compatibility if row["config_id"] in scaling_ids]
    second_compatibility = [row for row in compatibility if row["config_id"] not in scaling_ids]
    # Include requested but unexecuted/failed second-input comparisons explicitly.
    present_second = {(row["tag"], row.get("policy")) for row in second_compatibility}
    for row in rows:
        if row["suite"] == "scaling":
            continue
        for policy in ["original", "certified"]:
            if (row["tag"], policy) not in present_second:
                second_compatibility.append({key: row[key] for key in
                                             ["config_id", "tag", "family", "device", "repeat", "n", "g", "k_spatial", "k_env", "k_top", "status"]}
                                            | {"policy": policy, "qualified_compatibility": False,
                                               "analysis_available": False,
                                               "consumer_error": row["consumer_error_" + policy],
                                               "evidence": row["guard_abort_interpretation"] or row["error"] or row["cap_reason"] or "No completed compatibility audit for this planned job"})
    exclusions = read_json(ROOT / "settings/resource_exclusions.json")
    for name, record in exclusions.items():
        second_compatibility.append({"config_id": name, "status": record["status"],
                                     "n": record.get("n"), "g": record.get("g"),
                                     "family": "released_native", "qualified_compatibility": False,
                                     "analysis_available": False, "evidence": record.get("reason"),
                                     "estimated_single_covariance_bytes": record.get("single_covariance_float64_bytes")})
    outputs = {
        "scaling_runs.csv": (scaling, fields_for(scaling)),
        "scaling_summary.csv": (comparisons, fields_for(comparisons)),
        "scaling_attempts.csv": ([row for row in attempts if row["suite"] == "scaling"], fields_for(attempts, ["config_id", "family", "device", "repeat", "attempt", "tag"])),
        "worker_attempts.csv": (attempts, fields_for(attempts, ["config_id", "family", "device", "repeat", "attempt", "tag"])),
        "scaling_compatibility.csv": (scaling_compatibility, fields_for(scaling_compatibility, ["config_id", "tag", "policy", "qualified_compatibility"])),
        "second_input_runs.csv": ([row for row in rows if row["suite"] != "scaling"], fields_for(rows)),
        "second_input_compatibility.csv": (second_compatibility, fields_for(second_compatibility)),
        "discrepancies.csv": (discrepancy_rows, fields_for(discrepancy_rows, DISCREPANCY_FIELDS)),
        "consumer_record_refinements.csv": (refinement_rows, fields_for(refinement_rows, REFINEMENT_KEYS)),
        "consumer_discrepancy_details.csv": (consumer_details, fields_for(consumer_details, ["config_id", "tag", "baseline_tag", "policy", "query_id"])),
    }
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat()
    prior_outputs = [ROOT / name for name in outputs if (ROOT / name).exists()]
    summary_path = ROOT / "results/aggregate_analysis_stats.json"
    schema_path = ROOT / "results/aggregate_csv_schema.json"
    prior_outputs.extend(path for path in [summary_path, schema_path] if path.exists())
    if prior_outputs:
        history = ROOT / "results/aggregation_history" / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        history.mkdir(parents=True)
        for path in prior_outputs:
            shutil.copy2(path, history / path.name)
    for name, (records, fields) in outputs.items():
        write_csv(ROOT / name, records, fields)
    qualified = [row for row in comparisons if row["all_three_pairs_certified_compatible"]]
    stats = {
        "timestamp_utc": timestamp, "evidence_block": ROOT.name,
        "historical_results_pooled": False, "planned_scaling_jobs": len(scaling),
        "scaling_status_counts": dict(Counter(row["status"] for row in scaling)),
        "scaling_compatibility_policy_rows": len(scaling_compatibility),
        "planned_comparisons": len(comparisons), "qualified_three_repeat_comparisons": len(qualified),
        "qualified_compact_faster": sum(row["raw_complete_speedup"] > 1 for row in qualified),
        "qualified_compact_slower": sum(row["raw_complete_speedup"] < 1 for row in qualified),
        "qualified_compact_slower_rows": [{key: row[key] for key in
                                            ["config_id", "device", "baseline_family", "compact_family", "qualified_complete_speedup"]}
                                           for row in qualified if row["raw_complete_speedup"] < 1],
        "discrepancy_records": len(discrepancy_rows),
        "discrepancy_classifications": dict(Counter(row.get("classification") for row in discrepancy_rows)),
        "original_discrepancy_classifications": dict(Counter(row.get("original_classification") for row in discrepancy_rows)),
        "non_context_discrepancy_records": sum(not is_true(row.get("is_unchanged_context")) for row in discrepancy_rows),
        "consumer_refinement": refinement_stats,
        "second_input_worker_statuses": dict(Counter(row["status"] for row in rows if row["suite"] != "scaling")),
        "suspension_invalid_worker_tags": [row["tag"] for row in rows if row["suspension_detected"]],
        "suspended_guard_abort_interpretations": {row["tag"]: row["guard_abort_interpretation"] for row in rows
                                                   if row["guard_abort_interpretation"]},
        "resource_exclusions": exclusions,
        "measurement_definition_note": "complete_primary_process_seconds = guarded process wall minus measured diagnostic extras. Unlike worker complete_primary_seconds, this retains interpreter launch, report serialization, and interpreter exit. It is a derived boundary from the same fresh process, not a separate diagnostic-free execution. Original worker/protocol evidence is preserved.",
        "memory_note": "Whole-process host peaks include diagnostics and optional sidecar work; primary Torch peaks are captured before those diagnostics. NVML is whole-device, not process attributed.",
        "qualified_speedup_note": "Only all three paired repetitions with complete valid timing and certified numerical/index/persistence/consumer equivalence on both methods. Raw ratios are descriptive and carry no equivalence claim.",
        "summarizer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf8")
    schema_path.write_text(json.dumps({"timestamp_utc": timestamp,
                                       "outputs": {name: {"rows": len(records), "fields": fields}
                                                   for name, (records, fields) in outputs.items()}}, indent=2), encoding="utf8")
    print(json.dumps({"planned_scaling_jobs": len(scaling), "status_counts": stats["scaling_status_counts"],
                      "qualified_three_repeat_comparisons": len(qualified), "discrepancies": len(discrepancy_rows)}))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.parse_args()
    aggregate()
