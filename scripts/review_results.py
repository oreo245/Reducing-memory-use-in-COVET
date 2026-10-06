"""Check saved historical records without running numerical experiments.

This verifies table arithmetic and recorded gates. It cannot independently
recompute distances or consumers from the excluded expression/graph arrays.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import struct
import zipfile


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric(value):
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def true(value):
    return value is True or str(value).lower() == "true"


def reject_nonfinite(value):
    raise ValueError("Non-finite JSON number " + value)


def array(data):
    """Read the small frozen NPY metadata using only the standard library."""
    handle = io.BytesIO(data)
    if handle.read(6) != b"\x93NUMPY":
        raise ValueError("Not a NumPy array")
    major, minor = handle.read(2)
    width = 2 if major == 1 else 4
    size = int.from_bytes(handle.read(width), "little")
    header = ast.literal_eval(handle.read(size).decode("utf8" if major == 3 else "latin1"))
    dtype, shape = header["descr"], header["shape"]
    if not isinstance(dtype, str) or "O" in dtype or header["fortran_order"]:
        raise ValueError("Unexpected object/structured/Fortran selection")
    kind, item_size = dtype[1], int(dtype[2:])
    payload = handle.read()
    count = math.prod(shape)
    byte_size = item_size * 4 if kind == "U" else item_size
    if len(payload) != count * byte_size:
        raise ValueError("Selection payload length differs from shape")
    if kind in "iu":
        values = [int.from_bytes(payload[i:i + byte_size], "little" if dtype[0] != ">" else "big", signed=kind == "i")
                  for i in range(0, len(payload), byte_size)]
    elif kind == "U":
        values = [payload[i:i + byte_size].decode("utf-32-le" if dtype[0] != ">" else "utf-32-be").rstrip("\0")
                  for i in range(0, len(payload), byte_size)]
    elif kind == "b":
        values = list(payload)
    elif kind == "f":
        values = [x[0] for x in struct.iter_unpack((">" if dtype[0] == ">" else "<") + {4: "f", 8: "d"}[item_size], payload)]
    else:
        raise ValueError("Unexpected selection dtype " + dtype)
    return {"dtype": dtype, "shape": list(shape), "payload_sha256": hashlib.sha256(payload).hexdigest(), "values": values}


class Review:
    def __init__(self, package, source=None):
        self.package, self.source = package, source
        self.errors, self.checks = [], Counter()
        self.files, self.csv, self.json, self.arrays = {}, {}, {}, {}
        self.schemas = {}

    def schema(self, value):
        identity = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]
        self.schemas[identity] = value
        return identity

    def check(self, category, condition, detail):
        self.checks[category] += 1
        if not condition:
            self.errors.append({"check": category, "detail": detail})

    def same(self, category, actual, expected, detail):
        left, right = numeric(actual), numeric(expected)
        equal = actual in (None, "") and expected in (None, "") if left is None or right is None else math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-10)
        self.check(category, equal, detail)

    def load(self):
        # New real-data verification belongs to its own report. Historical input
        # files, tables, and frozen selections are fully traversed here.
        for folder in ("results", "data/provenance", "reproduction/settings", "src/covet_compact/_vendor", "verification"):
            for path in sorted((self.package / folder).rglob("*")):
                if not path.is_file() or path.suffix not in (".json", ".csv", ".npy", ".npz"):
                    continue
                if folder == "verification" and path.name not in ("core_packaging_changes.json", "docs_packaging_changes.json", "evidence_packaging_changes.json", "example_summary.json", "excluded_artifacts.json", "installed_checks.json", "package_checks.json", "package_manifest.json", "repro_packaging_changes.json", "runtime_checks.json"):
                    continue
                rel = path.relative_to(self.package).as_posix()
                record = {"bytes": path.stat().st_size, "sha256": sha256(path)}
                try:
                    if path.suffix == ".csv":
                        with path.open(newline="", encoding="utf8") as handle:
                            reader = csv.DictReader(handle)
                            rows = list(reader)
                        fields = reader.fieldnames
                        self.check("csv_schema", bool(fields) and len(set(fields)) == len(fields), rel)
                        self.check("csv_schema", all(None not in row and None not in row.values() for row in rows), rel)
                        self.csv[rel] = rows
                        record.update(kind="csv", rows=len(rows), schema=self.schema({"columns": fields}))
                        for row in rows:
                            for field, value in row.items():
                                if field.endswith("_json") and value:
                                    json.loads(value)
                    elif path.suffix == ".json":
                        obj = json.loads(path.read_text(encoding="utf8"), parse_constant=reject_nonfinite)
                        self.json[rel] = obj
                        record.update(kind="json", schema=self.schema({"top_level_type": type(obj).__name__, "top_level_keys": list(obj) if isinstance(obj, dict) else None}))
                    elif path.suffix == ".npy":
                        item = array(path.read_bytes())
                        self.arrays[rel] = item
                        record.update(kind="selection_array", **{k: v for k, v in item.items() if k != "values"})
                    else:
                        members = {}
                        with zipfile.ZipFile(path) as archive:
                            self.check("selection_schema", archive.testzip() is None, rel)
                            for name in archive.namelist():
                                item = array(archive.read(name))
                                members[name.removesuffix(".npy")] = item
                        self.arrays[rel] = members
                        record.update(kind="selection_bundle", arrays={name: {k: v for k, v in item.items() if k != "values"} for name, item in members.items()})
                    self.check("file_parse", True, rel)
                except Exception as error:
                    self.check("file_parse", False, rel + ": " + str(error))
                self.files[rel] = record

    def identities(self):
        configurations = self.json["reproduction/settings/configurations.json"]["configurations"]
        self.configs = {row["id"]: row for row in configurations}
        self.check("config_identity", len(self.configs) == 12, "12 historical selected inputs")
        for config in configurations:
            cfg, n, g = config["id"], config["n"], config["g"]
            for key in ("row_indices", "gene_indices", "root_ids", "pairs", "observed_ids", "selected_identities"):
                rel = "reproduction/" + config[key]
                expected = config["selection_files"][key]
                self.check("selection_hash", rel in self.files and self.files[rel]["sha256"] == expected["sha256"] and self.files[rel]["bytes"] == expected["bytes"], cfg + " " + key)
            def selected(key):
                return self.arrays["reproduction/" + config[key]]
            rows, genes = selected("row_indices"), selected("gene_indices")
            self.check("selection_identity", rows["shape"] == [n] and rows["values"] == sorted(set(rows["values"])), cfg + " sorted source rows")
            self.check("selection_identity", genes["shape"] == [g] and genes["values"] == list(range(g)), cfg + " source gene prefix")
            for key, shape in (("root_ids", [config["root_count"]]), ("pairs", [config["pair_count"], 2]), ("observed_ids", [config["observed_count"]])):
                item = selected(key)
                self.check("selection_identity", item["shape"] == shape and all(0 <= x < n for x in item["values"]), cfg + " " + key)
            bundle = selected("selected_identities")
            self.check("selection_identity", set(bundle) == {"cell_ids", "gene_ids", "source_rows"}, cfg + " identity keys")
            self.check("selection_identity", bundle["cell_ids"]["shape"] == [n] and len(set(bundle["cell_ids"]["values"])) == n, cfg + " cell identities")
            self.check("selection_identity", bundle["gene_ids"]["shape"] == [g] and len(set(bundle["gene_ids"]["values"])) == g, cfg + " gene identities")
            for key, expected_key in (("cell_ids", "source_cell_ids_sha256"), ("gene_ids", "gene_ids_sha256")):
                self.check("selection_identity", bundle[key]["payload_sha256"] == config[expected_key]["sha256_contiguous_bytes"], cfg + " " + key + " payload hash")
            if config["suite"] != "second_merfish":
                self.check("selection_identity", bundle["source_rows"]["values"] == rows["values"], cfg + " full Xenium source positions")
            else:
                manifest = self.json["data/provenance/merfish_input_manifest.json"]
                for key, expected_key in (("source_rows", "source_rows"), ("cell_ids", "cell_ids"), ("gene_ids", "genes")):
                    self.check("selection_identity", bundle[key]["payload_sha256"] == manifest["metadata_arrays"][expected_key]["sha256_contiguous_bytes"], cfg + " MERFISH full-source mapping " + key)
        previous = set()
        for n in (512, 1024, 2048, 4096, 8192, 74132):
            values = self.arrays[f"reproduction/settings/selections/xenium_rows_n{n}.npy"]["values"]
            self.check("selection_identity", previous <= set(values) and all(0 <= value < 74132 for value in values), "nested Xenium N=" + str(n))
            previous = set(values)

    def tables(self):
        runs = self.csv["results/scaling_runs.csv"]
        second = self.csv["results/second_input_runs.csv"]
        self.runs = {row["tag"]: row for row in runs + second}
        self.check("run_identity", len(self.runs) == len(runs) + len(second), "unique 215 planned worker tags")
        plan = self.json["reproduction/settings/job_plan.json"]
        jobs = {row["tag"]: row for name in ("initial_planned_jobs", "scaling_remaining_jobs", "second_preferred_jobs", "fallback_jobs") for row in plan[name]}
        self.check("run_identity", set(jobs) == set(self.runs), "job-plan worker join")
        schema = self.json["results/evidence/aggregate_csv_schema.json"]["outputs"]
        for name, expected in schema.items():
            rel = "results/" + name
            self.check("csv_recorded_schema", self.schemas[self.files[rel]["schema"]]["columns"] == expected["fields"] and len(self.csv[rel]) == expected["rows"], rel)
        for tag, row in self.runs.items():
            config = self.configs[row["config_id"]]
            for field, key in (("n", "n"), ("g", "g"), ("k_spatial", "k"), ("k_env", "k_env"), ("k_top", "k_top")):
                self.same("run_identity", row[field], config[key], tag + " " + field)
            for field in ("config_id", "family", "device", "repeat", "suite"):
                self.check("run_identity", str(row[field]) == str(jobs[tag][field]), tag + " " + field)
            result_rel = "results/evidence/" + row["result_path"]
            process_rel = "results/evidence/" + row["process_record_path"]
            self.check("run_record_join", process_rel in self.json and (row["status"] != "complete" or result_rel in self.json), tag)
            result, process = self.json.get(result_rel, {}), self.json[process_rel]
            self.same("run_record_join", row["process_wall_seconds"], process["process_wall_seconds"], tag + " process wall")
            for field in ("peak_rss_bytes", "peak_private_bytes", "peak_windows_pagefile_commit_bytes", "gpu_device_used_before_bytes", "gpu_device_peak_used_bytes"):
                self.same("run_record_join", row[field], process.get(field), tag + " " + field)
            if row["status"] != "complete":
                self.check("incomplete_evidence", not true(row["timing_eligible_for_comparison"]) and row["complete_primary_process_seconds"] == "", tag + " excluded incomplete runtime")
                continue
            for field in ("complete_worker_seconds_before_report", "diagnostic_extras_seconds", "complete_primary_seconds", "compute_primary_seconds", "remaining_worker_overhead_seconds"):
                self.same("run_record_join", row[field], result[field], tag + " " + field)
            for field, value in result["precision"].items():
                self.check("precision", str(row["precision_" + field]) == str(value), tag + " " + field)
            self.check("precision", row["precision_graph_storage_dtype"] == "float32", tag + " graph storage")
            expected = "float64" if row["family"] == "factor64" else "float32"
            self.check("precision", row["precision_representation_dtype"] == expected, tag + " representation")
            if row["family"] == "packed_sklearn":
                self.check("precision", "library" in row["precision_search_dtype"], tag + " sklearn accumulation qualification")
            else:
                self.check("precision", row["precision_search_dtype"] == expected, tag + " nominal search")
            val = lambda key: float(row[key])
            self.same("timing_arithmetic", row["complete_primary_process_seconds"], val("process_wall_seconds") - val("diagnostic_extras_seconds"), tag + " adjusted process")
            self.same("timing_arithmetic", row["complete_primary_seconds"], val("complete_worker_seconds_before_report") - val("diagnostic_extras_seconds"), tag + " adjusted worker")
            self.same("timing_arithmetic", row["compute_primary_seconds"], val("complete_primary_seconds") - val("stage_imports_and_module_load_seconds") - val("stage_cuda_initialization_seconds"), tag + " compute")
            self.same("timing_arithmetic", row["startup_report_exit_residual_seconds"], val("process_wall_seconds") - val("complete_worker_seconds_before_report"), tag + " residual")
            self.same("timing_arithmetic", row["diagnostic_extras_seconds"], sum(result["diagnostics"].values()), tag + " diagnostic sum")
            self.same("timing_arithmetic", row["remaining_worker_overhead_seconds"], val("complete_worker_seconds_before_report") - sum(result["stages"].values()) - val("diagnostic_extras_seconds"), tag + " worker stage sum")
            self.check("timing_eligibility", true(row["timing_eligible_for_comparison"]) and true(row["timing_valid_no_detected_suspend"]) and not true(row["suspension_detected"]) and row["process_exit_code"] == "0" and val("estimated_system_suspend_seconds") < 2, tag)
        self.compatibility()
        self.summary()
        self.discrepancies()
        self.reports()

    def compatibility(self):
        rows = self.csv["results/scaling_compatibility.csv"] + self.csv["results/second_input_compatibility.csv"]
        complete = [row for row in rows if row["status"] == "completed"]
        lookup = {(row["tag"], row["policy"]): row for row in complete}
        self.check("compatibility_join", len(lookup) == len(complete) == 428, "428 unique completed method/policy rows")
        for row in complete:
            tag, policy = row["tag"], row["policy"]
            for field in ("qualified_compatibility", "consumer_rows_exactly_equal", "consumer_rows_differ", "numerical_graph_compatibility", "reference_contract_passed", "fixed_sample_selection_identical", "saved_consumer_replay_passed", "neighbor_metadata_passed", "sidecar_exact_access_passed", "worker_graph_roundtrip_passed", "baseline_validation_passed"):
                self.check("compatibility_join", row[field] == self.runs[tag][policy + "_" + field], tag + " " + policy + " " + field)
            baseline = lookup[row["baseline_tag"], policy]
            self.check("compatibility_gate", true(row["baseline_validation_passed"]) == true(baseline["qualified_compatibility"]), tag + " validated same-device baseline")
            self.check("compatibility_gate", baseline["device"] == row["device"], tag + " within-device comparison")
            numerical = (all(true(row[field]) for field in ("graph_shape_ok", "every_row_has_k_stored_edges", "finite_nonnegative_weights")) and int(row["self_edges"]) == 0 and numeric(row["graph_max_tolerance_ratio"]) <= 1 and int(row["meaningful_boundary_substitutions"]) == 0)
            self.check("compatibility_gate", numerical == true(row["numerical_graph_compatibility"]), tag + " " + policy + " numerical gate")
            required = ("reference_contract_passed", "fixed_sample_selection_identical", "frozen_observed_ids_identical", "numerical_graph_compatibility", "saved_consumer_replay_passed", "neighbor_metadata_passed", "worker_graph_roundtrip_passed", "baseline_is_released_reference", "consumer_rows_exactly_equal", "baseline_validation_passed")
            qualified = (row["worker_status"] == "complete" and all(true(row[field]) for field in required) and numeric(row["pair_max_tolerance_ratio"]) <= 1 and (row["family"] != "factor64" or numeric(row["root_max_relative_error"]) <= 1e-8) and row["sidecar_exact_access_passed"] != "False" and row["shared_rule_changes_only_certified_weights"] != "False")
            self.check("compatibility_gate", qualified == true(row["qualified_compatibility"]), tag + " " + policy + " strict consumer gate")
            self.same("graph_shape", row["nnz_including_zeros"], int(row["n"]) * int(row["k_env"]), tag + " stored directed graph edges")
            self.check("compatibility_gate", (int(row["consumer_rows_differ"]) == 0) == true(row["consumer_rows_exactly_equal"]), tag + " consumer rows")
            self.check("precision", true(row["float64_root_gate_applied"]) == (row["family"] == "factor64"), tag + " float64 root gate")
            self.check("precision", row["pair_precision_bound"] == ("float64" if row["family"] == "factor64" else "float32"), tag + " pair bound")
        for config in self.configs:
            archive = self.csv["results/evidence/compatibility_" + config + ".csv"]
            matching = [row for row in complete if row["config_id"] == config]
            self.check("compatibility_join", len(archive) == len(matching), config + " complete aggregate rows")
            for archived in archive:
                final = lookup[archived["tag"], archived["policy"]]
                self.check("compatibility_join", all(final[key] == value for key, value in archived.items()), config + " unchanged detailed audit row")

    def summary(self):
        runs = self.csv["results/scaling_runs.csv"]
        lookup = {(row["config_id"], row["device"], row["family"], int(row["repeat"])): row for row in runs}
        summaries = self.csv["results/scaling_summary.csv"]
        identities = set()
        for row in summaries:
            cfg, device = row["config_id"], row["device"]
            identity = (cfg, device, row["baseline_family"], row["compact_family"])
            self.check("summary_join", identity not in identities, str(identity))
            identities.add(identity)
            left = [lookup[cfg, device, row["baseline_family"], rep] for rep in range(3)]
            right = [lookup[cfg, device, row["compact_family"], rep] for rep in range(3)]
            qualified = all(true(item["certified_qualified_compatibility"]) and true(item["certified_consumer_rows_exactly_equal"]) for item in left + right)
            self.check("summary_gate", qualified == true(row["all_three_pairs_certified_compatible"]) == (row["status"] == "qualified"), str(identity))
            self.check("summary_gate", row["complete_valid_paired_repetitions"] == "3" and row["missing_or_invalid_repetitions"] == "[]" and true(row["all_three_paired_repetitions_complete"]), str(identity))
            precision = ("native_configured_task_different_search_precision" if row["compact_family"] == "factor64" else "float32_representation_control_sklearn_accumulation_library_dependent" if row["baseline_family"] == "packed_sklearn" else "matched_nominal_float32_representation_search_with_compact_QR_fallback")
            self.check("precision", row["precision_comparison_class"] == precision, str(identity))
            for label, items in (("baseline", left), ("compact", right)):
                for field, value in row.items():
                    match = re.fullmatch(label + r"_(.+)_(median|min|max)", field)
                    if match and match[1] in items[0]:
                        values = [numeric(item[match[1]]) for item in items]
                        expected = {"median": statistics.median, "min": min, "max": max}[match[2]](values) if all(value is not None for value in values) else None
                        self.same("summary_statistics", value, expected, str(identity) + " " + field)
            for name, metric in (("complete", "complete_primary_process_seconds"), ("worker_primary", "complete_primary_seconds"), ("compute", "compute_primary_seconds"), ("full_process", "process_wall_seconds")):
                ratio = statistics.median(float(item[metric]) for item in left) / statistics.median(float(item[metric]) for item in right)
                self.same("summary_ratio", row["raw_" + name + "_speedup"], ratio, str(identity) + " " + name)
                self.same("summary_ratio", row["qualified_" + name + "_speedup"], ratio if qualified else None, str(identity) + " qualified " + name)
                paired = [float(a[metric]) / float(b[metric]) for a, b in zip(left, right)]
                for statistic, function in (("median", statistics.median), ("min", min), ("max", max)):
                    self.same("summary_ratio", row["paired_" + name + "_ratio_" + statistic], function(paired), str(identity) + " paired " + name)
            for name, metric in (("rss", "peak_rss_bytes"), ("private", "peak_private_bytes"), ("torch_allocated", "torch_primary_peak_allocated_bytes"), ("torch_reserved", "torch_primary_peak_reserved_bytes"), ("representation", "representation_bytes")):
                baseline = statistics.median(float(item[metric]) for item in left)
                compact = statistics.median(float(item[metric]) for item in right)
                ratio = baseline / compact if compact > 0 else None
                self.same("memory_arithmetic", row["raw_" + name + "_ratio_baseline_over_compact"], ratio, str(identity) + " " + name)
                self.same("memory_arithmetic", row["qualified_" + name + "_ratio_baseline_over_compact"], ratio if qualified else None, str(identity) + " qualified " + name)
                self.same("memory_arithmetic", row[name + "_bytes_saved_by_compact"], baseline - compact, str(identity) + " saved " + name)
            ratio = float(row["raw_complete_speedup"])
            self.same("summary_ratio", row["compact_complete_runtime_reduction_percent"], 100 * (1 - 1 / ratio), str(identity) + " runtime reduction")
            self.check("summary_gate", row["runtime_direction_descriptive"] == ("compact_faster" if ratio > 1 else "compact_slower" if ratio < 1 else "equal"), str(identity) + " direction")
        qualified = [row for row in summaries if row["status"] == "qualified"]
        self.headlines = {"scaling_runs": len(runs), "paired_comparisons": len(summaries), "qualifying_comparisons": len(qualified), "qualifying_faster": sum(float(row["raw_complete_speedup"]) > 1 for row in qualified), "qualifying_slower": sum(float(row["raw_complete_speedup"]) < 1 for row in qualified), "original_qualified_workers": sum(true(row["original_qualified_compatibility"]) for row in runs), "shared_qualified_workers": sum(true(row["certified_qualified_compatibility"]) for row in runs), "faster_reduction_at_most_10_percent": sum(0 < float(row["compact_complete_runtime_reduction_percent"]) <= 10 for row in qualified), "faster_reduction_over_10_percent": sum(float(row["compact_complete_runtime_reduction_percent"]) > 10 for row in qualified)}
        for key, expected in (("scaling_runs", 201), ("paired_comparisons", 54), ("qualifying_comparisons", 44), ("qualifying_faster", 39), ("qualifying_slower", 5)):
            self.check("headline", self.headlines[key] == expected, key)
        self.slower = [{key: row[key] for key in ("config_id", "device", "baseline_family", "compact_family", "qualified_complete_speedup")} for row in qualified if float(row["raw_complete_speedup"]) < 1]
        self.nonqualifying = [{key: row[key] for key in ("config_id", "device", "baseline_family", "compact_family", "raw_complete_speedup", "status")} for row in summaries if row["status"] != "qualified"]

    def discrepancies(self):
        records = self.csv["results/discrepancies.csv"]
        details = self.csv["results/consumer_discrepancy_details.csv"]
        refinements = self.csv["results/consumer_record_refinements.csv"]
        keys = ("config_id", "tag", "baseline_tag", "policy", "kind", "query_id", "neighbor_id")
        lookup = {tuple(row[key] for key in keys): row for row in refinements}
        self.check("discrepancy_join", len(lookup) == len(refinements) == 432, "unique consumer refinement records")
        used = set()
        for row in records:
            self.check("discrepancy_identity", row["tag"] in self.runs and row["baseline_tag"] in self.runs, row["tag"])
            identities = self.arrays["reproduction/" + self.configs[row["config_id"]]["selected_identities"]]
            query = int(row["query_id"])
            self.check("discrepancy_identity", identities["cell_ids"]["values"][query] == row["query_cell_id"] and str(identities["source_rows"]["values"][query]) == row["query_source_row"], row["tag"] + " query/source IDs")
            key = tuple(row[field] for field in keys)
            item = lookup.get(key)
            if row["kind"] == "consumer_selection":
                self.check("discrepancy_join", item is not None, str(key))
                used.add(key)
                for field in ("original_classification", "refined_classification", "consumer_discrepancy_type", "baseline_rank", "method_rank", "is_membership_disagreement", "is_order_change", "is_unchanged_context"):
                    self.check("discrepancy_join", row[field] == item[field], str(key) + " " + field)
            elif row["classification"] == "Distance-equivalent cutoff tie":
                self.check("recorded_tie_bound", abs(float(row["independent_distance"]) - float(row["exact_cutoff_distance"])) <= float(row["fixed_error_bound"]), str(key))
        self.check("discrepancy_join", used == set(lookup), "every refinement matched")
        for row in details:
            baseline = json.loads(row["baseline_neighbor_ids_json"])
            method = json.loads(row["method_neighbor_ids_json"])
            self.check("consumer_detail", len(baseline) == len(method) == 5 and (baseline == method) == true(row["ordered_array_equal"]) and (set(baseline) == set(method)) == true(row["unordered_set_equal"]), row["tag"])
            for field, expected in (("removed_ids_json", sorted(set(baseline) - set(method))), ("added_ids_json", sorted(set(method) - set(baseline)))):
                self.check("consumer_detail", sorted(json.loads(row[field])) == expected, row["tag"] + " " + field)
            for change in json.loads(row["changed_positions_json"]):
                left, right = change["baseline_neighbor_evidence"], change["method_neighbor_evidence"]
                if not left.get("evidence_available") or not right.get("evidence_available"):
                    continue
                gap = abs(left["independent_distance"] - right["independent_distance"])
                bound = left["fixed_error_bound"] + right["fixed_error_bound"]
                self.same("consumer_detail", change["independent_distance_gap"], gap, row["tag"] + " independent gap")
                self.same("consumer_detail", change["sum_of_existing_fixed_bounds"], bound, row["tag"] + " fixed bound sum")
                self.check("recorded_tie_bound", true(change["within_existing_fixed_bounds"]) == (gap <= bound), row["tag"] + " recorded tie")
        self.discrepancy_counts = {"records": len(records), "consumer_details": len(details), "consumer_refinements": len(refinements), "classifications": dict(Counter(row["classification"] for row in records)), "original_classifications": dict(Counter(row["original_classification"] for row in records)), "kinds": dict(Counter(row["kind"] for row in records))}

    def reports(self):
        stats = self.json["results/evidence/aggregate_analysis_stats.json"]
        mapping = {"planned_scaling_jobs": "scaling_runs", "planned_comparisons": "paired_comparisons", "qualified_three_repeat_comparisons": "qualifying_comparisons", "qualified_compact_faster": "qualifying_faster", "qualified_compact_slower": "qualifying_slower"}
        for field, headline in mapping.items():
            self.same("json_report_arithmetic", stats[field], self.headlines[headline], field)
        self.check("json_report_arithmetic", stats["discrepancy_classifications"] == self.discrepancy_counts["classifications"] and stats["original_discrepancy_classifications"] == self.discrepancy_counts["original_classifications"], "aggregate discrepancy classifications")
        summaries = self.csv["results/scaling_summary.csv"]
        key = lambda row: tuple(row[name] for name in ("config_id", "device", "baseline_family", "compact_family"))
        lookup = {key(row): row for row in summaries}
        interpreted = self.json["results/evidence/scaling_interpretation.json"]
        self.check("json_report_arithmetic", len(interpreted["all_comparisons"]) == 54, "all interpreted comparisons retained")
        memory_fields = {"rss": "peak_rss_bytes", "private": "peak_private_bytes", "torch_allocated": "torch_primary_peak_allocated_bytes", "torch_reserved": "torch_primary_peak_reserved_bytes", "representation": "representation_bytes"}
        aliases = {"exact_consumer_qualified": "all_three_pairs_certified_compatible", "complete_runtime_reduction_percent": "compact_complete_runtime_reduction_percent"}
        canonical = {}
        for item in interpreted["all_comparisons"]:
            row = lookup[key(item)]
            canonical[key(item)] = item
            for field, value in item.items():
                column = aliases.get(field, field)
                if column in row:
                    if isinstance(value, bool):
                        self.check("json_report_arithmetic", value == true(row[column]), str(key(item)) + " " + field)
                    elif isinstance(value, (float, int)) or value is None:
                        self.same("json_report_arithmetic", row[column], value, str(key(item)) + " " + field)
                    else:
                        self.check("json_report_arithmetic", row[column] == value, str(key(item)) + " " + field)
            for statistic, value in item["paired_complete_ratio"].items():
                self.same("json_report_arithmetic", row["paired_complete_ratio_" + statistic], value, str(key(item)) + " paired ratio")
            for metric, sides in item["timing_seconds"].items():
                for side, summary in sides.items():
                    for statistic, value in summary.items():
                        self.same("json_report_arithmetic", row[f"{side}_{metric}_{statistic}"], value, str(key(item)) + " timing " + metric)
            for metric, sides in item["memory_bytes"].items():
                for side, summary in sides.items():
                    for statistic, value in summary.items():
                        self.same("json_report_arithmetic", row[f"{side}_{memory_fields[metric]}_{statistic}"], value, str(key(item)) + " memory " + metric)
            for kind in ("raw", "qualified"):
                for metric, value in item[kind + "_memory_ratios"].items():
                    self.same("json_report_arithmetic", row[f"{kind}_{metric}_ratio_baseline_over_compact"], value, str(key(item)) + " " + kind + " memory ratio")
        def embedded(obj):
            if isinstance(obj, dict):
                if all(name in obj for name in ("config_id", "device", "baseline_family", "compact_family", "timing_seconds")):
                    self.check("json_report_join", obj == canonical[key(obj)], str(key(obj)) + " repeated interpreted row")
                for value in obj.values():
                    embedded(value)
            elif isinstance(obj, list):
                for value in obj:
                    embedded(value)
        embedded(interpreted)
        for config in self.configs:
            analysis = self.json["results/evidence/analysis_" + config + ".json"]
            policies = self.csv["results/evidence/compatibility_" + config + ".csv"]
            self.same("json_report_join", analysis["policy_rows"], len(policies), config + " policy rows")
            self.same("json_report_join", analysis["runs_analyzed"], len(policies) / 2, config + " completed methods")
            self.same("json_report_join", analysis["discrepancy_records"], len(self.csv["results/evidence/discrepancies_" + config + ".csv"]), config + " raw discrepancy records")
            for policy, field in (("original", "all_original_consumers_equal"), ("certified", "all_certified_consumers_equal")):
                self.check("json_report_join", analysis[field] == all(true(row["consumer_rows_exactly_equal"]) for row in policies if row["policy"] == policy), config + " " + policy + " consumer summary")
        reporting = self.json["results/evidence/final_reporting_checks.json"]
        for name, count in reporting["row_counts"].items():
            self.same("json_report_arithmetic", count, len(self.csv["results/" + name]), name + " recorded count")

    def archival(self):
        manifest = json.loads((self.package / "verification/evidence_packaging_changes.json").read_text())
        counts = Counter()
        for item in manifest["files"]:
            packaged = self.package / item["packaged_path"]
            self.check("archival_packaged_hash", packaged.exists() and sha256(packaged) == item["packaged_sha256"] and packaged.stat().st_size == item["packaged_bytes"], item["packaged_path"])
            counts["byte_identical" if item["byte_identical"] else "rewritten_location_metadata"] += 1
            if self.source is not None:
                source = self.source / item["source_path"]
                self.check("archival_original_hash", source.exists() and sha256(source) == item["source_sha256"] and source.stat().st_size == item["source_bytes"], item["source_path"])
                counts["original_source_files_checked"] += 1
                if packaged.suffix == ".csv":
                    with source.open(newline="", encoding="utf8") as handle:
                        rows = list(csv.DictReader(handle))
                    current = self.csv[item["packaged_path"]]
                    self.check("original_csv_values", len(rows) == len(current), item["packaged_path"])
                    for left, right in zip(rows, current):
                        self.check("original_csv_values", set(left) == set(right) and all(left[key] == right[key] for key in left if key != "command"), item["packaged_path"])
                        if "command" in left:
                            old_command, new_command = json.loads(left["command"]), json.loads(right["command"])
                            self.check("original_csv_values", old_command[1:] == new_command[1:] and new_command[0] == "python", item["packaged_path"] + " interpreter-only normalization")
                elif packaged.suffix == ".json":
                    old = json.loads(source.read_text(encoding="utf8"))
                    new = self.json.get(item["packaged_path"], json.loads(packaged.read_text(encoding="utf8")))
                    def leaves(obj, prefix=()):
                        if isinstance(obj, dict):
                            return {k: v for key, value in obj.items() for k, v in leaves(value, prefix + (key,)).items()}
                        if isinstance(obj, list):
                            return {k: v for index, value in enumerate(obj) for k, v in leaves(value, prefix + (index,)).items()}
                        return {prefix: obj}
                    original, updated = leaves(old), leaves(new)
                    self.check("original_json_outcomes", set(original) == set(updated) and all(updated[key] == value for key, value in original.items() if not isinstance(value, str)), item["packaged_path"])
                    changed = {"/" + "/".join(str(part).replace("~", "~0").replace("/", "~1") for part in key) for key, value in original.items() if updated.get(key) != value}
                    self.check("original_json_outcomes", changed == set(item["changes"]), item["packaged_path"] + " recorded changed fields")
                    self.check("original_json_outcomes", all(isinstance(value, str) and re.search(r"[A-Za-z]:[\\/]|/mnt/|/home/", value) for key, value in original.items() if updated.get(key) != value), item["packaged_path"] + " location-only edits")
        lock = self.json["reproduction/settings/protocol_lock.json"]
        for name, digest in lock["sha256"].items():
            target = ("docs/evidence/" + name.removesuffix(".md") + ".txt") if name.endswith("PROTOCOL.md") else "reproduction/" + name if name.startswith("settings/") else None
            if target is not None:
                self.check("protocol_lock", sha256(self.package / target) == digest, name)
            elif self.source is not None:
                path = self.source / manifest["source_root"] / name
                self.check("historical_script_lock", path.exists() and sha256(path) == digest, name)
        # Audit hashes name original result bytes, which differ from sanitized
        # public copies. Compare these with source hashes, not public hashes.
        source_hashes = {item["source_path"]: item["source_sha256"] for item in manifest["files"]}
        included, excluded = 0, 0
        for rel, obj in self.json.items():
            if rel.startswith("results/evidence/analysis_") and isinstance(obj, dict):
                for name, digest in obj.get("artifact_sha256", {}).items():
                    original = manifest["source_root"] + "/" + name.replace("\\", "/")
                    if original in source_hashes:
                        included += 1
                        self.check("audit_original_result_hash", source_hashes[original] == digest, original)
                    else:
                        excluded += 1
        self.archival_counts = {**counts, "audit_hashes_for_included_original_records": included, "excluded_array_hashes_not_recomputed": excluded, "original_source_access_used": self.source is not None}

    def report(self):
        return {"schema_version": 1, "scope": "Historical result/provenance audit; no numerical experiments or result edits", "passed": not self.errors, "checks": dict(self.checks), "errors": self.errors, "headlines": self.headlines, "qualifying_slower_comparisons": self.slower, "nonqualifying_comparisons": self.nonqualifying, "discrepancies": self.discrepancy_counts, "archival_verification": self.archival_counts, "reviewed_files": self.files, "schemas": self.schemas, "limits": ["Arithmetic and recorded qualification are independently checked here; original numerical measurements are not repeated.", "Independent root/pair/graph distances and actual historical consumer arrays cannot be recomputed from the upload payload because expression, graphs, independent arrays and factor sidecars are excluded.", "Historical audit artifact hashes identify original bytes. Public location-metadata rewrites have separately verified new hashes.", "Raw acquisition checksums and full-source gene/cell/coordinate truth require source acquisition; bundled identity arrays verify frozen metadata consistency.", "Native Torch/factor32 matches nominal float32 representation/search, with the existing float64 QR fallback. Sklearn accumulation depends on the library. Factor64 comparisons use different search precision.", "Adjusted process time is measured process wall minus diagnostic extras, not a directly measured diagnostics-free process. Host peaks include diagnostics; primary Torch peaks have a separate boundary.", "Qualifications compare same-device selected references. MERFISH validation is within-source; complete Xenium discrepancies and interrupted/nonqualifying rows remain visible.", "New real-data execution results are reported separately; this audit does not relabel historical records as newly executed."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source-project", type=Path, help="Optional original Project directory for archival source hashes only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    review = Review(args.package.resolve(), args.source_project.resolve() if args.source_project else None)
    review.load()
    review.identities()
    review.tables()
    review.archival()
    report = review.report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"passed": report["passed"], "reviewed_files": len(review.files), "checks": sum(review.checks.values()), "errors": len(review.errors), "headlines": review.headlines}, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
