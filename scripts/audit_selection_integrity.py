"""Independently audit saved November CUDA results without rerunning workloads.

Requires NumPy/SciPy and the external benchmark archive. Reads the published
summaries, raw worker/guard receipts, prepared inputs and saved graph/consumer
arrays. Writes a new JSON report; existing reports are never overwritten.
It imports neither the selector nor the benchmark/export implementation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np
from scipy import sparse


MEASURED_COMMIT = "43a75f730c637339a4b9a8c78ef037ceef0d5765"
MEASURED_SELECTOR_SHA256 = "af22a794b5932811f5155b11eb2a6ff39216fc250a2924b8107b0ddf35bd82b0"
RELEASED_METHODS = {(family, device) for family, device in (
    ("packed", "cuda"), ("factor64", "cuda"), ("factor32", "cuda"),
    ("packed_sklearn", "cpu"), ("factor64", "cpu"),
)}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def array_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def same_number(left, right):
    return bool(np.isfinite(left) and np.isfinite(right)
                and np.isclose(left, right, rtol=1e-12, atol=1e-12))


def csv_matches_json(path, records):
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows, columns = list(reader), reader.fieldnames
    if len(rows) != len(records) or len({row["tag"] for row in rows}) != len(records):
        return False
    if set(columns) != {key for row in records for key in row}:
        return False
    lookup = {row["tag"]: row for row in records}
    for row in rows:
        if row["tag"] not in lookup:
            return False
        for key, value in row.items():
            expected = lookup[row["tag"]].get(key)
            if value != ("" if expected is None else str(expected)):
                return False
    return True


def consumer_from_csr(graph, observed, k_top):
    """Rebuild the released sparse selection with NumPy, without PRISM.

    These archived graphs have a fixed stored degree. Stable ordering follows
    their actual CSR order after excluding zeros, self and non-observed donors.
    """
    n = graph.shape[0]
    degree = np.diff(graph.indptr)
    if not len(degree) or np.any(degree != degree[0]):
        raise ValueError("This audit expects the archive's fixed stored degree")
    columns = graph.indices.reshape(n, int(degree[0]))
    values = graph.data.reshape(columns.shape)
    donor_mask = np.zeros(n, dtype=bool)
    donor_mask[observed] = True
    valid = (donor_mask[columns] & (columns != np.arange(n)[:, None])
             & np.isfinite(values) & (values != 0))
    if np.any(valid.sum(axis=1) < k_top):
        raise ValueError("Saved graph has too few valid observed donors")
    order = np.argsort(np.where(valid, values, np.inf), axis=1,
                       kind="stable")[:, :k_top]
    return np.take_along_axis(columns, order, axis=1)


def compare_saved(left_graph, right_graph, left_consumer, right_consumer):
    """Compare edge identities using integer keys, including stored zeros."""
    n = left_graph.shape[0]
    left_keys = (np.repeat(np.arange(n, dtype=np.int64),
                           np.diff(left_graph.indptr)) * n + left_graph.indices)
    right_keys = (np.repeat(np.arange(n, dtype=np.int64),
                            np.diff(right_graph.indptr)) * n + right_graph.indices)
    common, left_at, right_at = np.intersect1d(
        left_keys, right_keys, assume_unique=True, return_indices=True)
    error = np.abs(left_graph.data[left_at].astype(np.float64)
                   - right_graph.data[right_at].astype(np.float64))
    different = np.any(left_consumer != right_consumer, axis=1)
    membership = np.any(np.sort(left_consumer, axis=1)
                        != np.sort(right_consumer, axis=1), axis=1)
    return {
        "support_symmetric_difference": int(len(left_keys) + len(right_keys) - 2 * len(common)),
        "support_union": int(len(left_keys) + len(right_keys) - len(common)),
        "matched_edge_max_absolute_difference": float(error.max()) if len(error) else 0.,
        "consumer_order_differing_rows": int(different.sum()),
        "consumer_membership_differing_rows": int(membership.sum()),
        "differing_query_ids_first_32": np.flatnonzero(different)[:32].tolist(),
        "exact_consumer_agreement": not bool(different.any()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True,
                        help="External cuda_extension_2026-11-11 workspace")
    parser.add_argument("--output", type=Path, required=True,
                        help="New JSON report path; must not already exist")
    parser.add_argument("--repository", type=Path,
                        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    archive, repo, output = args.archive.resolve(), args.repository.resolve(), args.output.resolve()
    if output.exists():
        parser.error("--output already exists; choose a new path")

    failures = []
    check_count = 0

    def check(label, condition):
        nonlocal check_count
        check_count += 1
        passed = bool(condition)
        if not passed:
            failures.append(label)
        return passed

    published = repo / "results/selection_20261111"
    public_runs = read(published / "runs.json")
    public_comparisons = read(published / "comparisons.json")
    check("33 distinct published selector workers", len(public_runs) == 33
          and len({r["tag"] for r in public_runs}) == 33)
    check("33 distinct published comparisons", len(public_comparisons) == 33
          and len({r["tag"] for r in public_comparisons}) == 33)
    check("selector CSV matches its JSON export",
          csv_matches_json(published / "comparisons.csv", public_comparisons))
    raw_tags = {p.parent.name for p in (archive / "selection_runs").glob("*/result.json")
                if not p.parent.name.startswith("smoke_")}
    check("archive/published selector tag sets match", raw_tags == {r["tag"] for r in public_runs})
    raw_runs, selector_records, input_records = {}, [], {}
    fixture = archive / "data/xenium_scaling"
    prepared = read(fixture / "prepared_manifest.json")
    prepared_checks = {}
    for name, identity in prepared["prepared_files"].items():
        path = fixture / name
        prepared_checks[name] = check("prepared boundary " + name,
            path.stat().st_size == identity["bytes"] and digest(path) == identity["sha256"])
    expression = np.load(fixture / "X.npy", mmap_mode="r", allow_pickle=False)
    with np.load(fixture / "metadata.npz", allow_pickle=False) as stored:
        metadata = {name: stored[name] for name in stored.files}

    def input_identity(config):
        key = (config["row_indices"], config["gene_indices"], config["observed_ids"])
        if key not in input_records:
            rows = np.load(archive / key[0], allow_pickle=False)
            genes = np.load(archive / key[1], allow_pickle=False)
            observed = np.load(archive / key[2], allow_pickle=False)
            log_expression = np.log1p(np.asarray(expression[np.ix_(rows, genes)], dtype=np.float64))
            identities = {
                "expression_sha256_contiguous_bytes": array_digest(log_expression),
                "cell_names_sha256_contiguous_bytes": array_digest(np.asarray(metadata["cell_ids"][rows], dtype=str)),
                "gene_names_sha256_contiguous_bytes": array_digest(np.asarray(metadata["genes"][genes], dtype=str)),
                "observed_ids_sha256_contiguous_bytes": array_digest(observed),
                "spatial_coordinates_sha256_contiguous_bytes": array_digest(metadata["coords"][rows]),
                "batch_labels_sha256_contiguous_bytes": array_digest(np.asarray(metadata["batches"][rows], dtype=str)),
            }
            input_records[key] = {"selections": list(key), "shape": list(log_expression.shape),
                                  "identities": identities}
        return input_records[key]

    for public in public_runs:
        tag = public["tag"]
        directory = archive / "selection_runs" / tag
        raw_path, guard_path = directory / "result.json", archive / "runs" / f"selection__{tag}.process.json"
        raw, guard = read(raw_path), read(guard_path)
        raw_runs[tag] = raw
        checks = {}
        def rc(name, condition):
            checks[name] = check(tag + ": " + name, condition)
        rc("raw_receipt_matches_published_fields", all(public.get(k) == v for k, v in raw.items()))
        rc("guard_matches_published_fields", all(guard.get(k) == v for k, v in public["process"].items()))
        command = guard["command"]
        rc("worker_and_guard_identity", raw["tag"] == tag
           and guard["tag"] == "selection__" + tag
           and public["artifact_directory"] == tag
           and all(command[command.index(flag) + 1] == str(raw[name])
                   for flag, name in (("--tag", "tag"), ("--mode", "requested_mode"),
                       ("--dtype", "dtype"), ("--device", "device"), ("--repeat", "repeat"))))
        eligible = (raw["status"] == "complete" and guard["exit_code"] == 0
                    and guard.get("cap_reason") is None
                    and guard.get("timing_valid_no_detected_suspend") is True)
        rc("complete_and_timing_eligible", eligible and public["timing_eligible"] is True)
        rc("pipeline_time_sum", same_number(raw["pipeline_seconds"],
                                              raw["graph_pipeline_seconds"] + raw["consumer_seconds"]))
        rc("historical_selector_hash", raw["execution_context"]["selection_source_sha256"] == MEASURED_SELECTOR_SHA256)
        identity = input_identity(raw["configuration"])
        rc("independently_recomputed_input_identity", raw["input_identity"] == identity["identities"]
           and identity["shape"] == [raw["configuration"]["n"], raw["configuration"]["g"]])
        graph = sparse.load_npz(directory / "graph.npz")
        consumer = np.load(directory / "consumer.npy", allow_pickle=False)
        n, context = raw["configuration"]["n"], raw["execution_context"]
        rc("saved_shapes_and_edge_count", list(graph.shape) == raw["graph"]["shape"] == [n, n]
           and graph.nnz == raw["graph"]["stored_edges"] == n * min(context["k_env"], n - 1)
           and list(consumer.shape) == raw["graph"]["consumer_shape"] == [n, context["k_top"]])
        rc("valid_canonical_graph", graph.has_canonical_format and str(graph.dtype) == "float32"
           and np.isfinite(graph.data).all() and np.all(graph.data >= 0)
           and not np.any(graph.indices == np.repeat(np.arange(n), np.diff(graph.indptr))))
        observed = np.load(archive / raw["configuration"]["observed_ids"], allow_pickle=False)
        rc("consumer_recomputed_from_saved_graph", np.array_equal(
            consumer, consumer_from_csr(graph, observed, context["k_top"])))
        rc("recorded_sample_and_roundtrip_checks", raw["sampled_validation"]["passed"] is True
           and raw["csr_roundtrip_identical"] is True and raw["consumer_roundtrip_identical"] is True)
        selector_records.append({"tag": tag, "checks": checks, "raw_result_sha256": digest(raw_path),
            "guard_sha256": digest(guard_path), "graph_sha256": digest(directory / "graph.npz"),
            "consumer_sha256": digest(directory / "consumer.npy")})
    del expression, metadata

    comparison_records, decisions = [], []
    def cohort(row):
        return json.dumps([row["configuration"], row["input_identity"], row["execution_context"],
                           row["dtype"], row["device"], row["repeat"]], sort_keys=True)
    cohorts = defaultdict(dict)
    for row in raw_runs.values():
        key, mode = cohort(row), row["requested_mode"]
        check(row["tag"] + ": unique cohort/mode", mode not in cohorts[key])
        cohorts[key][mode] = row
    for public in public_comparisons:
        raw = raw_runs[public["tag"]]
        peers = cohorts[cohort(raw)]
        baseline = peers["dense"]
        left = archive / "selection_runs" / raw["tag"]
        right = archive / "selection_runs" / baseline["tag"]
        a, b = np.load(left / "consumer.npy", allow_pickle=False), np.load(right / "consumer.npy", allow_pickle=False)
        actual = compare_saved(sparse.load_npz(left / "graph.npz"),
                               sparse.load_npz(right / "graph.npz"), a, b)
        identity_ok = (public["baseline_tag"] == baseline["tag"]
            and public["mode"] == raw["requested_mode"] and public["selected_backend"] == raw["selected_backend"]
            and public["n"] == raw["configuration"]["n"] and public["g"] == raw["configuration"]["g"]
            and public["k"] == raw["configuration"]["k"])
        actual["published_comparison_matches"] = check(raw["tag"] + ": recomputed comparison",
            identity_ok and all((same_number(value, public[key]) if isinstance(value, float)
                                 else value == public[key]) for key, value in actual.items())
            and same_number(public["pipeline_seconds"], raw["pipeline_seconds"])
            and public["cuda_peak_allocated_bytes"] == raw["cuda_primary_peak_allocated_bytes"]
            and same_number(public["dense_over_method_time_ratio"], baseline["pipeline_seconds"] / raw["pipeline_seconds"]))
        comparison_records.append({"tag": raw["tag"], **actual})
        if raw["requested_mode"] == "auto":
            fastest = min((peers["dense"], peers["compact"]), key=lambda row: row["pipeline_seconds"])
            selected = peers[raw["selected_backend"]]
            selected_ids = np.load(archive / "selection_runs" / selected["tag"] / "consumer.npy", allow_pickle=False)
            decision = {"tag": raw["tag"], "selected_backend": raw["selected_backend"],
                "fastest_fixed_backend": fastest["requested_mode"],
                "picked_fastest_fixed": raw["selected_backend"] == fastest["requested_mode"],
                "auto_minus_selected_fixed_seconds": raw["pipeline_seconds"] - selected["pipeline_seconds"],
                "auto_total_over_fastest_fixed_time": raw["pipeline_seconds"] / fastest["pipeline_seconds"],
                "auto_vs_selected_fixed_order_differing_rows": int(np.any(a != selected_ids, axis=1).sum())}
            check(raw["tag"] + ": automatic decision fields",
                public["auto_picked_fastest_fixed"] == decision["picked_fastest_fixed"]
                and public["fastest_fixed_backend"] == decision["fastest_fixed_backend"]
                and public["auto_selected_fixed_tag"] == selected["tag"]
                and public["auto_vs_selected_fixed_order_differing_rows"] == decision["auto_vs_selected_fixed_order_differing_rows"]
                and same_number(public["auto_minus_selected_fixed_seconds"], decision["auto_minus_selected_fixed_seconds"])
                and same_number(public["auto_total_over_fastest_fixed_time"], decision["auto_total_over_fastest_fixed_time"]))
            decisions.append(decision)
    check("11 of 11 automatic decisions select faster fixed mode", len(decisions) == 11
          and all(row["picked_fastest_fixed"] for row in decisions))
    groups = defaultdict(list)
    for row in raw_runs.values():
        c = row["configuration"]
        groups[(c["n"], c["g"], c["k"], row["requested_mode"])].append(row)
    medians = []
    for (n, g, k, mode), group in sorted(groups.items()):
        check(f"expected repetitions N{n}/G{g}/k{k}/{mode}",
              len(group) == (3 if n == 2048 else 1))
        medians.append({"n": n, "g": g, "k": k, "mode": mode, "runs": len(group),
            "pipeline_median_seconds": statistics.median(row["pipeline_seconds"] for row in group),
            "pipeline_min_seconds": min(row["pipeline_seconds"] for row in group),
            "pipeline_max_seconds": max(row["pipeline_seconds"] for row in group)})

    figure_path = repo / "docs/assets/cuda-validation-figure-data.json"
    figure = read(figure_path)
    for name in ("runs", "comparisons"):
        check("figure source hash " + name,
              figure["sources"][name]["sha256"] == digest(published / (name + ".json")))
    figure_regimes = figure["selector_regimes"] + figure["whole_input_regimes"]
    figure_keys = set()
    for regime in figure_regimes:
        for mode, summary in regime["modes"].items():
            key = (regime["n"], regime["g"], regime["k"], mode)
            figure_keys.add(key)
            group = groups[key]
            check(f"figure aggregate N{key[0]}/G{key[1]}/k{key[2]}/{mode}",
                  same_number(summary["median_seconds"], statistics.median(row["pipeline_seconds"] for row in group))
                  and same_number(summary["min_seconds"], min(row["pipeline_seconds"] for row in group))
                  and same_number(summary["max_seconds"], max(row["pipeline_seconds"] for row in group))
                  and {row["tag"] for row in summary["records"]} == {row["tag"] for row in group})
    check("figure covers every measured regime/mode", figure_keys == set(groups))

    released_path = repo / "results/cuda_replay_20261111/released_replay.json"
    released = read(released_path)
    check("released CSV matches its JSON export", csv_matches_json(
          repo / "results/cuda_replay_20261111/released_replay.csv", released["rows"]))
    check("five distinct released methods", len(released["rows"]) == 5
          and {(row["family"], row["device"]) for row in released["rows"]} == RELEASED_METHODS)
    with (repo / "results/cuda_replay_20261111/released_compatibility.csv").open(encoding="utf8", newline="") as stream:
        policies = {(row["tag"], row["policy"]): row for row in csv.DictReader(stream)}
    check("ten distinct released policy rows", len(policies) == 10)
    released_records = []
    for public in released["rows"]:
        tag = public["tag"]
        directory = archive / "runs" / tag
        raw_path, guard_path = directory / "result.json", archive / "runs" / (tag + ".process.json")
        raw, guard = read(raw_path), read(guard_path)
        checks = {}
        for name, path in (("worker_result_sha256", raw_path), ("guard_receipt_sha256", guard_path)):
            checks[name] = check(tag + ": " + name, digest(path) == public[name])
        checks["identity"] = check(tag + ": released identity",
            raw["config_id"] == "second_xenium_g064" and raw["family"] == public["family"]
            and raw["device"] == public["device"] and raw["repeat"] == 0
            and raw["attempt"] == 0 and guard["tag"] == tag)
        checks["complete_valid_timing"] = check(tag + ": released completed timing",
            raw["status"] == "complete" and guard["exit_code"] == 0
            and guard.get("cap_reason") is None and guard.get("timing_valid_no_detected_suspend") is True
            and public["timing_eligible"] is True)
        checks["adjusted_primary_time"] = check(tag + ": released primary time",
            same_number(public["adjusted_primary_process_seconds"],
                        guard["process_wall_seconds"] - raw["diagnostic_extras_seconds"]))
        checks["memory_receipt_matches"] = check(tag + ": released memory",
            public["peak_host_working_set_bytes"] == guard["peak_rss_bytes"]
            and public["peak_host_private_commit_bytes"] == guard["peak_private_bytes"]
            and public["torch_primary_peak_allocated_bytes"] == raw["cuda_primary"]["peak_allocated_bytes"])
        for policy in ("original", "certified"):
            graph = sparse.load_npz(directory / f"graph_{policy}.npz")
            with np.load(directory / f"indices_{policy}.npz", allow_pickle=False) as saved:
                consumer, observed = saved["consumer_global_neighbors"], saved["observed_target_ids"]
            checks[policy + "_consumer_recomputed"] = check(tag + ": " + policy + " consumer",
                np.array_equal(consumer, consumer_from_csr(graph, observed, 5)))
            audit = policies[(tag, policy)]
            baseline_dir = archive / "runs" / audit["baseline_tag"]
            with np.load(baseline_dir / f"indices_{policy}.npz", allow_pickle=False) as saved:
                control = saved["consumer_global_neighbors"]
            count = int(np.any(consumer != control, axis=1).sum())
            checks[policy + "_published_difference_count"] = check(tag + ": " + policy + " difference count",
                count == int(audit["consumer_rows_differ"]))
        released_records.append({"tag": tag, "checks": checks})

    current_source = digest(repo / "src/covet_compact/selection.py")
    source = {"measured_commit": MEASURED_COMMIT,
        "measured_selector_sha256": MEASURED_SELECTOR_SHA256,
        "current_selector_sha256": current_source,
        "current_source_equals_measured_source": current_source == MEASURED_SELECTOR_SHA256,
        "qualification": "Measured receipts retain their historical source hash. Subsequent small-reference/batch/dtype validation fixes are separate and do not rewrite historical measurements."}
    try:
        historical = subprocess.run(["git", "-C", str(repo), "show",
            MEASURED_COMMIT + ":src/covet_compact/selection.py"], check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
        source["historical_commit_blob_available"] = True
        source["historical_blob_matches_measured_sha256"] = check("historical selector blob matches measured hash",
            hashlib.sha256(historical).hexdigest() == MEASURED_SELECTOR_SHA256)
    except (OSError, subprocess.CalledProcessError):
        source["historical_commit_blob_available"] = False
        source["historical_blob_matches_measured_sha256"] = None
        source["historical_blob_note"] = "Git/history unavailable; receipt hashes still checked against the recorded measured-source SHA256."

    report = {"schema_version": 1, "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not failures, "checks_run": check_count, "failures": failures,
        "scope": "Independent CPU archive audit; no timed graph workers, GPU execution, training or exhaustive numerical root/cutoff oracle rerun.",
        "archive_name": archive.name,
        "reproduction": "python scripts/audit_selection_integrity.py --archive /path/to/cuda_extension_2026-11-11 --output /new/path/selection_independent_audit.json",
        "dependencies": {"numpy": np.__version__, "scipy": __import__("scipy").__version__},
        "auditor_sha256": digest(Path(__file__)),
        "published_input_sha256": {path.relative_to(repo).as_posix(): digest(path) for path in (
            published / "runs.json", published / "comparisons.json", published / "comparisons.csv",
            figure_path, released_path, repo / "results/cuda_replay_20261111/released_replay.csv",
            repo / "results/cuda_replay_20261111/released_compatibility.csv")},
        "prepared_boundary_checks": prepared_checks, "source_identity": source,
        "unique_input_selections": list(input_records.values()),
        "selector_workers_checked": len(selector_records), "selector_workers": selector_records,
        "saved_comparisons_checked": len(comparison_records), "saved_comparisons": comparison_records,
        "recomputed_pipeline_medians": medians, "automatic_decisions": decisions,
        "automatic_decision_count": len(decisions),
        "automatic_fastest_fixed_decisions": sum(row["picked_fastest_fixed"] for row in decisions),
        "released_workers_checked": len(released_records), "released_workers": released_records,
        "limitations": [
            "Rechecks the saved records and actual outputs, not the original hardware timings independently.",
            "Exact reconstructed log-expression hashes require compatible NumPy/platform arithmetic; the report records the auditing dependency versions.",
            "Checks recorded sampled-numerical/roundtrip verdicts without recomputing COVET roots or replaying the original save/load operation.",
            "Recomputed sparse consumers and graph differences preserve genuine whole-input disagreements; no neighbor repair or tie reclassification is performed.",
            "Five released raw/guard SHA256 checks bind those receipts to their published export; archived numerical-oracle verdicts are not independently regenerated here.",
        ]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "checks_run": check_count,
        "selector_workers": len(selector_records), "released_workers": len(released_records),
        "automatic_decisions": len(decisions), "failures": failures}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
