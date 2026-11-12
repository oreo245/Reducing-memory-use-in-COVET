"""Run one fresh selection benchmark or compare completed runs.

Expression boundaries and cell masks come from a prepared reproduction workspace.
Outputs stay in that workspace. Numerical checks sample independent SVD roots;
they are not an exhaustive full-input oracle or a training-quality evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback


def plain(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=plain) + "\n", encoding="utf8")


def sampled_oracle(expression, neighbors, mean, alpha, model, graph, pairs, root_ids):
    """Use independent SciPy thin SVD, checking only declared sampled entries."""
    import numpy as np
    from scipy.linalg import svd

    independent_mean = expression.mean(axis=0, dtype=np.float64)
    sums = expression.sum(axis=1, dtype=np.float64)
    independent_alpha = 1e-5 * np.sum((sums[neighbors] - independent_mean.sum()) ** 2, dtype=np.float64) / (len(expression) * expression.shape[1] ** 2 * (neighbors.shape[1] - 1))
    statistics_match = bool(np.allclose(mean, independent_mean, rtol=1e-12, atol=1e-14)
                            and np.isclose(alpha, independent_alpha, rtol=1e-12, atol=1e-14))
    rng = np.random.default_rng(20261111)
    positions = rng.choice(graph.nnz, min(256, graph.nnz), replace=False)
    rows = np.searchsorted(graph.indptr[1:], positions, side="right")
    edge_pairs = np.column_stack([rows, graph.indices[positions]])
    ids = np.unique(np.concatenate([root_ids, pairs.ravel(), edge_pairs.ravel()]))
    g = expression.shape[1]
    base = np.sqrt(alpha) * np.eye(g)
    roots = {}
    for i in ids:
        a = (expression[neighbors[i]] - mean) / np.sqrt(neighbors.shape[1] - 1)
        _, singular, vh = svd(a, full_matrices=False, lapack_driver="gesvd")
        roots[int(i)] = base + (vh.T * (np.sqrt(singular**2 + alpha) - np.sqrt(alpha))) @ vh
    expected_roots = np.stack([roots[int(i)] for i in root_ids])
    actual_roots = model.roots(root_ids)
    relative = np.linalg.norm(actual_roots - expected_roots, axis=(1, 2)) / np.maximum(
        np.linalg.norm(expected_roots, axis=(1, 2)), np.finfo(float).tiny
    )

    def values_and_bounds(sample, precision):
        distance = np.asarray([np.sum((roots[int(i)] - roots[int(j)]) ** 2) for i, j in sample])
        energy = np.asarray([np.sum(roots[int(i)] ** 2) + np.sum(roots[int(j)] ** 2) for i, j in sample])
        if precision == "float64":
            bound = 1e-10 * np.maximum(energy, 1) + 1e-8 * np.abs(distance)
        else:
            bound = 2e-5 * np.maximum(energy, 1) + 2e-4 * np.abs(distance)
        return distance, bound

    precision = str(model.factors.dtype) if hasattr(model, "factors") else str(model.features.dtype)
    expected, bound = values_and_bounds(pairs, precision)
    error = np.abs(model.distances(pairs) - expected)
    edge_expected, edge_bound = values_and_bounds(edge_pairs, "float32")
    edge_error = np.abs(graph.data[positions].astype(float) - edge_expected)
    root_gate = 1e-8 if precision == "float64" else 1e-5
    return {
        "scope": "Independent thin-SVD roots for sampled roots, first 128 frozen pairs and 256 sampled retained edges; no full support/cutoff oracle.",
        "independent_roots_constructed": len(ids), "root_count": len(root_ids),
        "full_reference_statistics_match": statistics_match,
        "independent_mean_max_absolute_error": float(np.max(np.abs(mean - independent_mean))),
        "independent_ridge_absolute_error": float(abs(alpha - independent_alpha)),
        "root_max_relative_error": float(relative.max()), "root_relative_gate": root_gate,
        "pair_count": len(pairs), "pair_max_error_bound_ratio": float((error / bound).max()),
        "edge_count": len(positions), "edge_max_error_bound_ratio": float((edge_error / edge_bound).max()),
        "passed": bool(statistics_match and relative.max() <= root_gate and np.all(error <= bound) and np.all(edge_error <= edge_bound)),
    }


def worker(args):
    import gc
    import numpy as np
    import psutil
    from scipy import sparse
    import torch
    from threadpoolctl import threadpool_limits
    from common import limit_cpu_affinity, load_prior, sync
    from benchmark_worker import load_configuration, load_input, selection
    from covet_compact.selection import compute_selected_graph
    import importlib.metadata
    import inspect
    result_context = {
        "query_chunk": args.query_chunk, "database_chunk": args.database_chunk,
        "construction_chunk": 64, "k_env": 30, "k_top": 5,
        "pilot_cells": args.pilot_cells, "pilot_repeats": 2,
        "tie_policy": "released Torch top-k", "zero_policy": "certified_identical_centered_outer_terms_v1",
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "package_version": importlib.metadata.version("compact-covet"),
        "selection_source_sha256": hashlib.sha256(Path(inspect.getsourcefile(compute_selected_graph)).read_bytes()).hexdigest(),
    }

    root = args.workspace.resolve()
    out = root / "selection_runs" / args.tag
    out.mkdir(parents=True, exist_ok=False)
    result = {"schema_version": 1, "tag": args.tag, "requested_mode": args.mode,
              "dtype": args.dtype, "device": args.device, "repeat": args.repeat,
              "status": "running", "execution_context": result_context, "timing_boundary": "Fresh process; pipeline includes auto pilot, construction, graph search, shared zero policy and released consumer. Input loading, serialization and sampled validation are separate."}
    try:
        limit_cpu_affinity(psutil.Process(), 4)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable in this interpreter")
            torch.cuda.init()
            torch.cuda.set_per_process_memory_fraction(min(1., 10 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
            torch.cuda.reset_peak_memory_stats()
        config = load_configuration(args.config_id)
        if args.spatial_k is not None:
            if args.spatial_k < 2 or args.spatial_k >= int(config["n"]):
                raise ValueError("spatial-k override must satisfy 2<=k<N")
            config.update(id=config["id"] + f"__spatial_k{args.spatial_k}", k=args.spatial_k)
        if args.gene_count is not None:
            if args.gene_count not in (64, 128, 243):
                raise ValueError("Only archived source-prefix gene selections are supported")
            config.update(g=args.gene_count, gene_indices=f"settings/selections/xenium_genes_g{args.gene_count:03d}.npy")
        started = time.perf_counter()
        obj = load_input(config)
        observed = selection(config, "observed_ids")
        result["input_loading_seconds"] = time.perf_counter() - started
        result["configuration"] = {key: config[key] for key in ("id", "n", "g", "k", "row_indices", "gene_indices", "observed_ids")}
        result["input_identity"] = {
            "expression_sha256_contiguous_bytes": hashlib.sha256(obj.layers["log"].tobytes()).hexdigest(),
            "cell_names_sha256_contiguous_bytes": hashlib.sha256(np.asarray(obj.obs_names, dtype=str).tobytes()).hexdigest(),
            "gene_names_sha256_contiguous_bytes": hashlib.sha256(np.asarray(obj.var_names, dtype=str).tobytes()).hexdigest(),
            "observed_ids_sha256_contiguous_bytes": hashlib.sha256(observed.tobytes()).hexdigest(),
            "spatial_coordinates_sha256_contiguous_bytes": hashlib.sha256(np.asarray(obj.obsm["spatial"]).tobytes()).hexdigest(),
            "batch_labels_sha256_contiguous_bytes": hashlib.sha256(np.asarray(obj.obs["batch"], dtype=str).tobytes()).hexdigest(),
        }
        prior = load_prior()
        print(json.dumps({"stage": "pipeline", "tag": args.tag, "shape": list(obj.shape), "mode": args.mode}), flush=True)
        started = time.perf_counter()
        obj, ref, model, info = compute_selected_graph(
            obj, prior, mode=args.mode, device=args.device, dtype=args.dtype,
            k_spatial=int(config["k"]), covet_gene_num=obj.n_vars, k_env=30,
            memory_budget_bytes=10 * 2**30, host_memory_budget_bytes=20 * 2**30,
            query_chunk=args.query_chunk, database_chunk=args.database_chunk,
            chunk_size=64, pilot_cells=args.pilot_cells,
        )
        sync(args.device)
        result["graph_pipeline_seconds"] = time.perf_counter() - started
        graph = obj.obsp["aot_distances"]
        result["selection"] = info["selection"]
        result["timings"] = info["timings"]
        result["diagnostics"] = info["diagnostics"]
        result["zero_contract"] = info["zero_contract"]
        result["selected_backend"] = info["selection"]["selected_backend"]
        result["graph"] = {"shape": list(graph.shape), "stored_edges": graph.nnz,
                           "stored_zeros": int(np.count_nonzero(graph.data == 0))}
        # Preserve the completed graph even if the released consumer rejects it.
        started = time.perf_counter()
        sparse.save_npz(out / "graph.npz", graph)
        result["serialization_seconds"] = time.perf_counter() - started
        result["status"] = "graph_complete"
        write(out / "result.json", result)
        started = time.perf_counter()
        consumer_error = None
        try:
            local, ids = prior.prepare_similarity_subset(graph, observed, 5, device=args.device, verbose=False)
            consumer = ids[local].cpu().numpy()
            sync(args.device)
        except Exception as exc:
            consumer_error = f"{type(exc).__name__}: {exc}"
            consumer = np.empty((obj.n_obs, 0), dtype=np.int64)
        result["consumer_seconds"] = time.perf_counter() - started
        result["consumer_error"] = consumer_error
        result["pipeline_seconds"] = result["graph_pipeline_seconds"] + result["consumer_seconds"]
        result["graph"]["consumer_shape"] = list(consumer.shape)
        result["cuda_primary_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated()) if args.device == "cuda" else None
        result["cuda_primary_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved()) if args.device == "cuda" else None
        np.save(out / "consumer.npy", consumer, allow_pickle=False)
        restored = sparse.load_npz(out / "graph.npz")
        result["csr_roundtrip_identical"] = all(np.array_equal(getattr(graph, key), getattr(restored, key)) for key in ("indptr", "indices", "data"))
        result["consumer_roundtrip_identical"] = None
        if consumer_error is None:
            check_local, check_ids = prior.prepare_similarity_subset(restored, observed, 5, device=args.device, verbose=False)
            result["consumer_roundtrip_identical"] = bool(np.array_equal(consumer, check_ids[check_local].cpu().numpy()))
            del check_local, check_ids
        del restored
        gc.collect()
        started = time.perf_counter()
        result["sampled_validation"] = sampled_oracle(
            np.asarray(ref.layers["log"]), info["spatial_neighbors"], model.mean, model.alpha,
            model, graph, selection(config, "pairs")[:128], selection(config, "root_ids"),
        )
        result["sampled_validation_seconds"] = time.perf_counter() - started
        result["status"] = ("consumer_failed" if consumer_error is not None else
                            "complete" if result["sampled_validation"]["passed"] and result["csr_roundtrip_identical"] and result["consumer_roundtrip_identical"] else "validation_failed")
        write(out / "result.json", result)
        print(json.dumps({key: result[key] for key in ("tag", "status", "selected_backend", "pipeline_seconds")}), flush=True)
        return result["status"] != "complete"
    except Exception as exc:
        result.update(status="runtime_error", error=f"{type(exc).__name__}: {exc}")
        write(out / "result.json", result)
        traceback.print_exc()
        return 1


def summarize(args):
    import numpy as np
    from scipy import sparse

    root = args.workspace.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    summaries = []
    runs = []
    for path in sorted((root / "selection_runs").glob("*/result.json")):
        row = json.loads(path.read_text())
        if row["tag"].startswith("smoke_"):
            continue
        row["artifact_directory"] = path.parent.name
        process_path = root / "runs" / ("selection__" + row["tag"] + ".process.json")
        process = json.loads(process_path.read_text()) if process_path.exists() else {}
        row["process"] = {key: process.get(key) for key in (
            "exit_code", "cap_reason", "process_wall_seconds", "peak_rss_bytes", "peak_private_bytes",
            "timing_valid_no_detected_suspend", "estimated_system_suspend_seconds")}
        row["timing_eligible"] = (row["status"] == "complete" and process.get("exit_code") == 0
                                  and process.get("cap_reason") is None
                                  and process.get("timing_valid_no_detected_suspend") is True)
        runs.append(row)
    for row in runs:
        if row["status"] != "complete":
            continue
        peers = [other for other in runs if other["status"] == "complete"
                 and other["configuration"] == row["configuration"]
                 and other["dtype"] == row["dtype"] and other["device"] == row["device"]
                 and other["repeat"] == row["repeat"] and other["requested_mode"] == "dense"
                 and other.get("input_identity") == row.get("input_identity")
                 and other.get("execution_context") == row.get("execution_context")]
        if len(peers) != 1:
            continue
        baseline = peers[0]
        graph = sparse.load_npz(root / "selection_runs" / row["artifact_directory"] / "graph.npz")
        dense = sparse.load_npz(root / "selection_runs" / baseline["artifact_directory"] / "graph.npz")
        consumer = np.load(root / "selection_runs" / row["artifact_directory"] / "consumer.npy")
        target = np.load(root / "selection_runs" / baseline["artifact_directory"] / "consumer.npy")
        left = graph.copy(); left.data = np.ones(graph.nnz, dtype=np.int8)
        right = dense.copy(); right.data = np.ones(dense.nnz, dtype=np.int8)
        union = (left + right).astype(bool).astype(np.int8)
        common = left.multiply(right)
        support_symmetric_difference = (left - right).nnz
        differences = (graph - dense).multiply(common)
        mismatch = np.any(consumer != target, axis=1)
        membership = np.any(np.sort(consumer, axis=1) != np.sort(target, axis=1), axis=1)
        auto_details = {}
        if row["requested_mode"] == "auto":
            fixed = [other for other in runs if other["status"] == "complete"
                     and other["configuration"] == row["configuration"]
                     and other["dtype"] == row["dtype"] and other["device"] == row["device"]
                     and other["repeat"] == row["repeat"] and other["requested_mode"] in ("dense", "compact")
                     and other.get("input_identity") == row.get("input_identity")
                     and other.get("execution_context") == row.get("execution_context")
                     and other["timing_eligible"]]
            chosen = [other for other in fixed if other["requested_mode"] == row["selected_backend"]]
            if row["timing_eligible"] and fixed and len(chosen) == 1:
                chosen_consumer = np.load(root / "selection_runs" / chosen[0]["artifact_directory"] / "consumer.npy")
                auto_details = {
                    "auto_selected_fixed_tag": chosen[0]["tag"],
                    "auto_minus_selected_fixed_seconds": row["pipeline_seconds"] - chosen[0]["pipeline_seconds"],
                    "auto_vs_selected_fixed_order_differing_rows": int(np.any(consumer != chosen_consumer, axis=1).sum()),
                    "fastest_fixed_backend": None,
                    "auto_picked_fastest_fixed": None,
                    "auto_total_over_fastest_fixed_time": None,
                }
                if len(fixed) == 2 and {other["requested_mode"] for other in fixed} == {"dense", "compact"}:
                    fastest = min(fixed, key=lambda other: other["pipeline_seconds"])
                    auto_details.update({
                        "fastest_fixed_backend": fastest["requested_mode"],
                        "auto_picked_fastest_fixed": row["selected_backend"] == fastest["requested_mode"],
                        "auto_total_over_fastest_fixed_time": row["pipeline_seconds"] / fastest["pipeline_seconds"],
                    })
        summaries.append({
            "tag": row["tag"], "baseline_tag": baseline["tag"], "mode": row["requested_mode"],
            "selected_backend": row["selected_backend"], "n": row["configuration"]["n"],
            "g": row["configuration"]["g"], "k": row["configuration"]["k"],
            "device": row["device"], "dtype": row["dtype"], "repeat": row["repeat"],
            "pipeline_seconds": row["pipeline_seconds"],
            "timing_eligible": row["timing_eligible"] and baseline["timing_eligible"],
            "dense_over_method_time_ratio": (baseline["pipeline_seconds"] / row["pipeline_seconds"]
                                             if row["timing_eligible"] and baseline["timing_eligible"] else None),
            "support_symmetric_difference": support_symmetric_difference,
            "support_union": union.nnz,
            "matched_edge_max_absolute_difference": float(np.max(np.abs(differences.data))) if differences.nnz else 0.,
            "consumer_order_differing_rows": int(mismatch.sum()),
            "consumer_membership_differing_rows": int(membership.sum()),
            "differing_query_ids_first_32": np.flatnonzero(mismatch)[:32].tolist(),
            "sampled_numerical_passed": row["sampled_validation"]["passed"],
            "exact_consumer_agreement": not bool(mismatch.any()),
            "cuda_peak_allocated_bytes": row["cuda_primary_peak_allocated_bytes"],
            **auto_details,
        })
    write(out / "runs.json", runs)
    write(out / "comparisons.json", summaries)
    if summaries:
        with (out / "comparisons.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in summaries for key in row)))
            writer.writeheader(); writer.writerows(summaries)
    print(json.dumps({"runs": len(runs), "comparisons": len(summaries), "output": str(out)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("worker")
    run.add_argument("--workspace", type=Path, required=True)
    run.add_argument("--config-id", required=True)
    run.add_argument("--gene-count", type=int)
    run.add_argument("--spatial-k", type=int, help="Explicit new neighborhood-stress scope; original configuration file is unchanged.")
    run.add_argument("--tag", required=True)
    run.add_argument("--mode", choices=["compact", "dense", "auto"], required=True)
    run.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    run.add_argument("--repeat", type=int, default=0)
    run.add_argument("--query-chunk", type=int, default=8)
    run.add_argument("--database-chunk", type=int, default=4096)
    run.add_argument("--pilot-cells", type=int, default=32)
    summary = commands.add_parser("summarize")
    summary.add_argument("--workspace", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "worker":
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            return worker(args)
    summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
