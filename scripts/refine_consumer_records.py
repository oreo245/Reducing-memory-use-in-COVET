"""Explain saved consumer mismatches without rerunning numerical work.

Read requested rows from uncompressed NPZ files with the Python standard
library. Reuse saved independent distances and fixed bounds; keep
qualification and archived numerical files unchanged.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import struct
import zipfile

from common import workspace_path
ROOT = workspace_path()
KEY_FIELDS = ("config_id", "tag", "baseline_tag", "policy", "kind", "query_id", "neighbor_id")
DETAIL_FIELDS = ("config_id", "tag", "baseline_tag", "policy", "query_id", "query_cell_id",
                 "baseline_neighbor_ids_json", "method_neighbor_ids_json", "ordered_array_equal",
                 "unordered_set_equal", "consumer_discrepancy_type", "changed_positions_json",
                 "removed_ids_json", "added_ids_json", "reordered_common_ids_json",
                 "unchanged_common_ids_json", "existing_independent_swap_bounds_passed",
                 "membership_replacement_bounds_passed", "evidence_note")
REFINEMENT_FIELDS = KEY_FIELDS + ("original_classification", "refined_classification",
                     "consumer_discrepancy_type", "baseline_rank", "method_rank",
                     "is_membership_disagreement", "is_order_change", "is_unchanged_context",
                     "rationale")


def compact(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def number(value):
    return float(value) if value not in (None, "") else None


def consumer_row(path, row_id):
    """Read one C-contiguous integer row without loading the other rows."""
    member = "consumer_global_neighbors.npy"
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
            raise ValueError(f"Expected uncompressed, unencrypted member: {path}:{member}")
        header_offset = info.header_offset
    with path.open("rb") as handle:
        handle.seek(header_offset)
        local = handle.read(30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError("Invalid ZIP local header")
        filename_size, extra_size = struct.unpack_from("<HH", local, 26)
        handle.seek(filename_size + extra_size, 1)
        magic_version = handle.read(8)
        if magic_version[:6] != b"\x93NUMPY":
            raise ValueError("Invalid NPY header")
        version = tuple(magic_version[6:])
        if version == (1, 0):
            header_size = struct.unpack("<H", handle.read(2))[0]
        elif version in ((2, 0), (3, 0)):
            header_size = struct.unpack("<I", handle.read(4))[0]
        else:
            raise ValueError(f"Unsupported NPY version {version}")
        metadata = ast.literal_eval(handle.read(header_size).decode("utf8" if version == (3, 0) else "latin1"))
        shape, dtype = metadata["shape"], metadata["descr"]
        if metadata["fortran_order"] or len(shape) != 2 or not 0 <= row_id < shape[0]:
            raise ValueError(f"Expected valid row of C-contiguous matrix: {metadata}, row={row_id}")
        formats = {"i8": "q", "i4": "i", "u8": "Q", "u4": "I"}
        if dtype[0] not in ("<", ">", "=", "|") or dtype[1:] not in formats:
            raise ValueError(f"Expected integer consumer IDs; got {dtype}")
        size = int(dtype[2:])
        handle.seek(row_id * shape[1] * size, 1)
        values = handle.read(shape[1] * size)
        if len(values) != shape[1] * size:
            raise ValueError("Truncated NPY consumer row")
        return list(struct.unpack((dtype[0] if dtype[0] != "|" else "=") + str(shape[1]) + formats[dtype[1:]], values))


def saved_evidence(record):
    if record is None:
        return {"independent_distance": None, "fixed_error_bound": None,
                "baseline_weight": None, "method_weight": None,
                "evidence_available": False}
    return {"independent_distance": number(record["independent_distance"]),
            "fixed_error_bound": number(record["fixed_error_bound"]),
            "baseline_weight": number(record["baseline_weight"]),
            "method_weight": number(record["method_weight"]),
            "evidence_available": True}


def compare_saved(first, second):
    a, b = saved_evidence(first), saved_evidence(second)
    if any(item[key] is None for item in (a, b) for key in ("independent_distance", "fixed_error_bound")):
        return {"independent_distance_gap": None, "sum_of_existing_fixed_bounds": None,
                "within_existing_fixed_bounds": None}
    gap = abs(a["independent_distance"] - b["independent_distance"])
    bound = a["fixed_error_bound"] + b["fixed_error_bound"]
    return {"independent_distance_gap": gap, "sum_of_existing_fixed_bounds": bound,
            "within_existing_fixed_bounds": gap <= bound}


def preserve(path):
    if path.exists():
        history = ROOT / "results" / "reporting_history" / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        history.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, history / path.name)


def write_csv(path, fields, rows):
    preserve(path)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config-id", action="append", help="Restrict input CSVs; default all available numerical audits")
    args = parser.parse_args()
    files = sorted((ROOT / "results").glob("discrepancies_*.csv"))
    if args.config_id:
        files = [path for path in files if path.stem[len("discrepancies_"):] in args.config_id]
    groups = defaultdict(list)
    source_hashes = {}
    for path in files:
        source_hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(newline="", encoding="utf8") as handle:
            for row in csv.DictReader(handle):
                if row["kind"] == "consumer_selection":
                    groups[(row["config_id"], row["tag"], row["baseline_tag"], row["policy"], int(row["query_id"]))].append(row)
    details, refinements = [], []
    row_cache = {}
    member_rows_read = 0
    for (config_id, tag, baseline_tag, policy, query_id), records in sorted(groups.items()):
        arrays = []
        for run_tag in (baseline_tag, tag):
            cache_key = (run_tag, policy, query_id)
            if cache_key not in row_cache:
                row_cache[cache_key] = consumer_row(ROOT / "runs" / run_tag / f"indices_{policy}.npz", query_id)
                member_rows_read += 1
            arrays.append(row_cache[cache_key])
        baseline, method = arrays
        if len(set(baseline)) != len(baseline) or len(set(method)) != len(method):
            raise ValueError(f"Duplicate consumer IDs prevent rank interpretation: {tag}, {policy}, {query_id}")
        baseline_ranks = {neighbor: rank for rank, neighbor in enumerate(baseline, 1)}
        method_ranks = {neighbor: rank for rank, neighbor in enumerate(method, 1)}
        bs, ms = set(baseline), set(method)
        by_id = {int(row["neighbor_id"]): row for row in records}
        if len(by_id) != len(records):
            raise ValueError(f"Duplicate discrepancy keys: {tag}, {policy}, {query_id}")
        ordered_equal, set_equal = baseline == method, bs == ms
        discrepancy_type = "no_saved_array_difference" if ordered_equal else "order_only" if set_equal else "membership"
        removed, added = sorted(bs - ms), sorted(ms - bs)
        reordered = sorted(neighbor for neighbor in bs & ms if baseline_ranks[neighbor] != method_ranks[neighbor])
        unchanged = sorted(neighbor for neighbor in bs & ms if baseline_ranks[neighbor] == method_ranks[neighbor])
        positions = []
        for index in range(max(len(baseline), len(method))):
            left = baseline[index] if index < len(baseline) else None
            right = method[index] if index < len(method) else None
            if left == right:
                continue
            positions.append({"rank_1_based": index + 1, "baseline_neighbor_id": left,
                              "method_neighbor_id": right, "baseline_neighbor_evidence": saved_evidence(by_id.get(left)),
                              "method_neighbor_evidence": saved_evidence(by_id.get(right)),
                              **compare_saved(by_id.get(left), by_id.get(right))})
        swap_checks = [item["within_existing_fixed_bounds"] for item in positions]
        swap_pass = all(swap_checks) if swap_checks and all(value is not None for value in swap_checks) else None
        replacement_checks = [compare_saved(by_id.get(left), by_id.get(right))["within_existing_fixed_bounds"]
                              for left in removed for right in added]
        replacement_pass = all(replacement_checks) if replacement_checks and all(value is not None for value in replacement_checks) else None
        details.append({"config_id": config_id, "tag": tag, "baseline_tag": baseline_tag,
                        "policy": policy, "query_id": query_id, "query_cell_id": records[0]["query_cell_id"],
                        "baseline_neighbor_ids_json": compact(baseline), "method_neighbor_ids_json": compact(method),
                        "ordered_array_equal": ordered_equal, "unordered_set_equal": set_equal,
                        "consumer_discrepancy_type": discrepancy_type, "changed_positions_json": compact(positions),
                        "removed_ids_json": compact(removed), "added_ids_json": compact(added),
                        "reordered_common_ids_json": compact(reordered), "unchanged_common_ids_json": compact(unchanged),
                        "existing_independent_swap_bounds_passed": swap_pass,
                        "membership_replacement_bounds_passed": replacement_pass,
                        "evidence_note": "Ranks are 1-based. Values/bounds come only from the frozen discrepancy CSV; null means not logged there. Bounds describe finite precision distance equivalence, not mathematical equality. Strict ordered-array qualification is unchanged."})
        for row in records:
            neighbor = int(row["neighbor_id"])
            baseline_rank, method_rank = baseline_ranks.get(neighbor), method_ranks.get(neighbor)
            membership = (neighbor in bs) != (neighbor in ms)
            moved = neighbor in bs & ms and baseline_rank != method_rank
            context = neighbor in bs & ms and baseline_rank == method_rank
            if context:
                classification = "Context: unchanged neighbor in reordered row"
                rationale = "This logged ID occupies the same position in both saved arrays; it is context, not an individual membership or order disagreement."
            elif moved and set_equal:
                classification = "Distance-equivalent rank-order tie" if swap_pass else "Other: rank-order mismatch requiring review"
                rationale = "Both saved arrays contain the same neighbor set; this ID changes rank. Actual exchanged distances satisfy the existing fixed bounds." if swap_pass else "The saved neighbor set is equal but rank differs; the existing logged evidence does not establish bounded equivalence for every exchanged position."
            elif membership:
                classification = row["classification"]
                rationale = "This ID is selected by only one saved consumer array. Original zero-edge/cutoff classification is retained; removed/added IDs and existing distance evidence are reported in the row supplement."
            elif moved:
                classification = "Context: common neighbor shifted in membership-changing row"
                rationale = "The ID is present in both saved arrays and shifts position while other IDs enter or leave; this is not an individual membership disagreement."
            else:
                classification = "Other: logged ID absent from both saved arrays"
                rationale = "Neither saved consumer array contains this logged ID; preserve the original record and investigate the artifact mismatch."
            refinements.append({**{key: row[key] for key in KEY_FIELDS},
                                "original_classification": row["classification"], "refined_classification": classification,
                                "consumer_discrepancy_type": discrepancy_type, "baseline_rank": baseline_rank,
                                "method_rank": method_rank, "is_membership_disagreement": membership,
                                "is_order_change": moved, "is_unchanged_context": context,
                                "rationale": rationale})
    write_csv(ROOT / "results/consumer_discrepancy_details.csv", DETAIL_FIELDS, details)
    write_csv(ROOT / "results/consumer_record_refinements.csv", REFINEMENT_FIELDS, refinements)
    summary = {"schema_version": 1, "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
               "input_configurations": [path.stem[len("discrepancies_"):] for path in files],
               "consumer_query_policy_method_groups": len(details), "refined_records": len(refinements),
               "saved_consumer_rows_read": member_rows_read, "new_distance_calculations": 0,
               "row_types": dict(Counter(row["consumer_discrepancy_type"] for row in details)),
               "record_types": dict(Counter(row["refined_classification"] for row in refinements)),
               "source_sha256": source_hashes,
               "strict_ordered_qualification_changed": False,
               "original_numerical_artifacts_modified": False,
               "scope": "Only consumer_selection records already reported by the frozen numerical audit are refined. Graph-support and other discrepancy kinds remain untouched."}
    output = ROOT / "results/consumer_refinement_summary.json"
    preserve(output)
    output.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(compact({key: summary[key] for key in ("consumer_query_policy_method_groups", "refined_records", "saved_consumer_rows_read", "row_types", "record_types")}))


if __name__ == "__main__":
    main()
