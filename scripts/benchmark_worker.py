"""Build, consume, and save one graph in a fresh configured worker.

Original-policy checks and factor sidecars have separate diagnostic timings.
The measured primary pipeline uses the shared zero rule.
"""
from __future__ import annotations

import time
WORKER_START = time.perf_counter()
import argparse
import gc
import json
from pathlib import Path
import sys
import traceback

import anndata as ad
import numpy as np
import pandas as pd
import psutil
from scipy import sparse
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from common import workspace_path
ROOT = workspace_path()
sys.dont_write_bytecode = True
from common import load_prior, sync, write, current_affinity
from prism_compact_adapter import compute_compact_covet, compute_compact_aot
from prism_compact_io import save_reference, StoredReference
from prism_zero_contract import (
    certificate_from_reference, apply_certified_zero_contract, POLICY,
)


def load_configuration(config_id):
    records = json.loads((ROOT / "settings/configurations.json").read_text(encoding="utf8"))
    records = records["configurations"] if isinstance(records, dict) else records
    matches = [record for record in records
               if record.get("id", record.get("config_id")) == config_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one configuration for {config_id!r}")
    return dict(matches[0])


def selection(config, name):
    return np.load(ROOT / config[name], allow_pickle=False)


def load_input(config):
    """Apply the frozen row/gene selection; create the same float64 log layer."""
    directory = ROOT / config["fixture_path"]
    rows = selection(config, "row_indices")
    genes = selection(config, "gene_indices")
    raw = np.load(directory / "X.npy", mmap_mode="r", allow_pickle=False)
    with np.load(directory / "metadata.npz", allow_pickle=False) as metadata:
        expression = np.array(raw[np.ix_(rows, genes)], copy=True)
        obj = ad.AnnData(
            expression,
            obs=pd.DataFrame({
                "batch": metadata["batches"][rows],
                "source_row": metadata["source_rows"][rows],
                "missing": np.ones(len(rows), dtype=np.int8),
            }, index=np.asarray(metadata["cell_ids"][rows], dtype=str)),
            # Every method sees exactly this panel. Do not trigger HVG refitting
            # or reuse a source 64-HVG mask for a requested intermediate panel.
            var=pd.DataFrame(index=np.asarray(metadata["genes"][genes], dtype=str)),
        )
        obj.obsm["spatial"] = np.array(metadata["coords"][rows], copy=True)
    obj.layers["log"] = np.log1p(np.asarray(expression, dtype=np.float64))
    if obj.shape != (int(config["n"]), int(config["g"])):
        raise ValueError(f"Frozen configuration shape mismatch: {obj.shape}")
    if not np.isfinite(obj.layers["log"]).all():
        raise ValueError("Finite prepared float64 expression required")
    return obj


def consume(prior, graph, observed, device):
    try:
        indices, target_ids = prior.prepare_similarity_subset(
            graph, observed, 5, device=device, verbose=False)
        selected = target_ids[indices].cpu().numpy()
        sync(device)
        return selected, None
    except Exception as exc:
        # Preserve graph/metadata and the exact failure. Empty selections are
        # explicitly marked by consumer_errors, never treated as success.
        return np.empty((graph.shape[0], 0), dtype=np.int64), f"{type(exc).__name__}: {exc}"


def save_graph_outputs(out, policy, graph, ref_ids, genes, neighbors,
                       distances, consumer_ids, observed):
    sparse.save_npz(out / f"graph_{policy}.npz", graph)
    np.savez(out / f"indices_{policy}.npz", reference_ids=ref_ids,
             gene_names=np.asarray(genes, dtype=str), neighbors=neighbors,
             distances=distances, consumer_global_neighbors=consumer_ids,
             observed_target_ids=observed)


def current_cuda(device):
    if device != "cuda":
        return {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}
    return {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}


def precision(family):
    details = {
        "input_dtype": "float64", "construction_dtype": "float64",
        "representation_dtype": "float64" if family == "factor64" else "float32",
        "search_dtype": "float64" if family == "factor64" else "float32",
        "graph_storage_dtype": "float32",
        "comparison_class": ("native_task_different_search_precision" if family == "factor64"
                             else "matched_representation_and_search_precision_control"),
        "qualification": "Compact cancellation fallback can accumulate in float64; stored graph dtype alone is not matched precision.",
    }
    if family == "packed_sklearn":
        details["search_dtype"] = "library_dependent_accumulation_from_float32_features"
        details["comparison_class"] = "float32_representation_control_sklearn_arithmetic_not_identical"
        details["qualification"] += " sklearn receives float32 features, but its internal distance accumulation is not set by the PRISM wrapper."
    return details


def run(args):
    config = load_configuration(args.config_id)
    tag = f"{args.config_id}__{args.family}__{args.device}__r{args.repeat}"
    if args.attempt:
        tag += f"__attempt{args.attempt}"
    out = ROOT / "runs" / tag
    out.mkdir(parents=True, exist_ok=False)
    stages = {}
    diagnostics = {}
    nested = {}
    arrays = {}
    errors = {"original": None, "certified": None}
    process = psutil.Process()
    from common import limit_cpu_affinity
    limit_cpu_affinity(process, 4)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda:0" if args.device == "cuda" else "cpu"
    result = {
        "schema_version": 1, "config_id": args.config_id, "config": config,
        "family": args.family, "device": args.device, "repeat": args.repeat,
        "attempt": args.attempt, "suite": config["suite"], "n": config["n"],
        "g": config["g"], "k_spatial": config["k"], "k_env": 30, "k_top": 5,
        "policy": POLICY, "precision": precision(args.family),
        "stages": stages, "diagnostics": diagnostics, "nested_stage_seconds": nested,
        "arrays": arrays, "consumer_errors": errors,
        "cpu_affinity": current_affinity(process), "threads": threadpool_info(),
        "torch_threads": torch.get_num_threads(), "tf32_matmul": False,
        "tf32_cudnn": False, "cache": "warm/unspecified OS cache; fresh process",
        "primary_output_requirement": "shared-rule graph and explicit neighbor/consumer metadata",
        "timing_note": "Primary exclusive stages exclude separately timed original-policy and validation/sidecar diagnostics. Nested function durations are not additive to enclosing stages.",
        "source_paths": {},
    }
    try:
        if args.family == "packed_sklearn" and args.device != "cpu":
            raise ValueError("The released sklearn baseline is CPU only")
        prior = load_prior()
        import prism_compact_adapter, prism_zero_contract, covet_compact.core
        for module in [prior, prism_compact_adapter, prism_zero_contract, covet_compact.core]:
            path = Path(module.__file__).resolve()
            import prism_compact_adapter
            package_root = Path(prism_compact_adapter.__file__).resolve().parent
            assert path.is_relative_to(package_root), path
            result["source_paths"][module.__name__] = str(path)
        stages["imports_and_module_load_seconds"] = time.perf_counter() - WORKER_START
        t = time.perf_counter()
        if args.device == "cuda":
            torch.cuda.init()
            total = torch.cuda.get_device_properties(0).total_memory
            # This limits Torch caching-allocator allocations, not all WDDM
            # device activity or allocations made by external libraries.
            torch.cuda.set_per_process_memory_fraction(min(1., 10*2**30/total), 0)
            result["cuda_allocator_cap_bytes"] = 10*2**30
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        stages["cuda_initialization_seconds"] = time.perf_counter() - t
        originals = {}
        phase = ["input"]
        native_capture = {}
        covariance_code = prior.calculate_covariance_matrices.__code__
        for name in ["_select_covet_expression", "batch_knn", "calculate_covariance_matrices",
                     "batch_matrix_sqrt", "covet_sqrt_to_aot_features", "build_aot_knn_graph",
                     "_remap_subset_graph_to_original", "_save_aot_neighbor_index_matrix"]:
            originals[name] = getattr(prior, name)
            def wrapped(*a, _name=name, **kw):
                sync(device)
                start = time.perf_counter()
                value = originals[_name](*a, **kw)
                sync(device)
                key = f"{phase[0]}::{_name}"
                nested[key] = nested.get(key, 0.) + time.perf_counter()-start
                if _name == "covet_sqrt_to_aot_features":
                    arrays["feature_work_array_bytes"] = value.nbytes
                    arrays["feature_shape"] = list(value.shape)
                return value
            setattr(prior, name, wrapped)

        def native_profile(frame, event, arg):
            if event == "return" and frame.f_code is covariance_code:
                names = ["global_mean", "kNNGraphIndex", "reg_term"]
                if not all(name in frame.f_locals for name in names):
                    return  # Do not mask an original exception during unwinding.
                for name in names:
                    value = frame.f_locals[name]
                    native_capture[name] = value.copy() if isinstance(value, np.ndarray) else value

        t = time.perf_counter()
        obj = load_input(config)
        observed = selection(config, "observed_ids")
        stages["input_selection_and_log_layer_seconds"] = time.perf_counter()-t
        phase[0] = "construction"
        t = time.perf_counter()
        model = None
        if args.family in ["native_full", "packed", "packed_sklearn"]:
            sys.setprofile(native_profile)
            try:
                obj, ref, cinfo = prior.compute_covet(
                    obj, k_spatial=int(config["k"]), covet_gene_num=int(config["g"]),
                    batch_size=256, copy_when_complete=True, verbose=False)
            finally:
                sys.setprofile(None)
            arrays["covariance_bytes"] = int(ref.obsm["COVET"].nbytes)
            arrays["root_bytes"] = int(ref.obsm["COVET_SQRT"].nbytes)
            if args.family != "native_full":
                del ref.obsm["COVET"]
            mean = native_capture["global_mean"]
            alpha = float(native_capture["reg_term"])
            nn = native_capture["kNNGraphIndex"]
            result["statistics_timing_note"] = "Native mean/ridge are inside the released covariance routine; its nested duration includes statistics and covariance construction. They are not falsely split into standalone timings."
        else:
            obj, ref, model, cinfo = compute_compact_covet(
                obj, prior, k_spatial=int(config["k"]), covet_gene_num=int(config["g"]),
                copy_when_complete=True, dtype="float64" if args.family == "factor64" else "float32",
                chunk_size=256)
            arrays["factor_bytes"] = int(model.factors.nbytes)
            arrays["mean_bytes"] = int(model.mean.nbytes)
            result["compact_construction_substages"] = cinfo["timings"]
            mean, alpha, nn = model.mean, model.alpha, cinfo["spatial_neighbors"]
        sync(device)
        stages["representation_construction_seconds"] = time.perf_counter()-t
        phase[0] = "graph"
        t = time.perf_counter()
        if model is None:
            obj, ref, ainfo = prior.compute_aot(
                obj, ref, k_env=30, device=device,
                compact_upper=args.family != "native_full",
                backend="sklearn" if args.family == "packed_sklearn" else "torch",
                use_chunking=True, chunk_size=256, store_neighbor_index=True,
                aot_feature_key="COVET_AOT_FEATURE" if args.family == "native_full" else None,
                symmetrize=False, verbose=False)
        else:
            obj, ref, ainfo = compute_compact_aot(
                obj, ref, model, prior, k_env=30, device=device,
                query_chunk=8, database_chunk=4096, symmetrize=False)
            result["compact_graph_substages"] = ainfo["timings"]
            arrays.update(ainfo["diagnostics"])
            assert all(key not in ref.obsm for key in ["COVET", "COVET_SQRT", "COVET_AOT_FEATURE"])
        sync(device)
        stages["graph_search_remap_metadata_seconds"] = time.perf_counter()-t

        # Preserve the old graph by reference: the existing zero wrapper copies
        # CSR and replaces the graph instead of modifying this object in place.
        # Consume/save the diagnostic after the primary pipeline, avoiding an
        # extra consumer and disk write between its numerical stages.
        original_graph = obj.obsp["aot_distances"]
        original_zero_count = int(np.count_nonzero(original_graph.data == 0))

        phase[0] = "equality_rule"
        t = time.perf_counter()
        groups = certificate_from_reference(ref, prior, cinfo)
        zero = apply_certified_zero_contract(obj, ref, prior, groups)
        sync(device)
        stages["equality_rule_seconds"] = time.perf_counter()-t
        result["zero_contract"] = {key: value for key, value in zero.items()
                                   if not key.startswith("neighbor_")}
        arrays["zero_groups_bytes"] = int(groups.nbytes)
        phase[0] = "consumer"
        t = time.perf_counter()
        graph = obj.obsp["aot_distances"]
        selected, errors["certified"] = consume(prior, graph, observed, device)
        # Match the existing non-training consumer boundary: actual target
        # feature indexing follows the released neighbor selections.
        checksum = None
        if errors["certified"] is None:
            payload = obj.layers["log"][selected].mean(axis=1)
            checksum = float(payload.sum())
            del payload
        sync(device)
        stages["released_consumer_and_target_indexing_seconds"] = time.perf_counter()-t
        phase[0] = "serialization"
        t = time.perf_counter()
        save_graph_outputs(out, "certified", graph, ainfo["ref_indices"],
                           cinfo["CovGenes"], zero["neighbor_indices"],
                           zero["neighbor_distances"], selected, observed)
        stages["primary_graph_metadata_serialization_seconds"] = time.perf_counter()-t
        result["cuda_primary"] = current_cuda(args.device)
        if result["cuda_primary"]["peak_reserved_bytes"] > 10*2**30:
            raise MemoryError("Primary Torch CUDA reservation exceeded 10 GiB")
        result["graph"] = {"shape": list(graph.shape), "nnz": int(graph.nnz),
                           "original_zero_weights": original_zero_count,
                           "certified_zero_weights": int(np.count_nonzero(graph.data == 0)),
                           "consumer_shape": list(selected.shape),
                           "consumer_feature_checksum": checksum}
        live = []
        for value in [*ref.obsm.values(), model.factors if model is not None else None,
                      model.mean if model is not None else None]:
            if isinstance(value, np.ndarray) and not any(np.shares_memory(value, other) for other in live):
                live.append(value)
        arrays["unique_live_ref_and_representation_numpy_bytes_after_graph"] = int(sum(value.nbytes for value in live))
        result["primary_saved_artifact_bytes"] = int(sum((out / name).stat().st_size for name in
                                                         ["graph_certified.npz", "indices_certified.npz"]))
        result["primary_saved_graph_bytes"] = int((out / "graph_certified.npz").stat().st_size)

        phase[0] = "original_diagnostics"
        t = time.perf_counter()
        original_ids, errors["original"] = consume(prior, original_graph, observed, device)
        save_graph_outputs(out, "original", original_graph, ainfo["ref_indices"],
                           cinfo["CovGenes"], ainfo["neighbor_indices"],
                           ainfo["neighbor_distances"], original_ids, observed)
        diagnostics["original_consumer_and_serialization_seconds"] = time.perf_counter()-t

        phase[0] = "validation_diagnostics"
        t = time.perf_counter()
        np.savez(out / "contract.npz", mean=mean, alpha=alpha, spatial_neighbors=nn,
                 reference_ids=np.asarray(cinfo["ref_indices"], dtype=np.int64),
                 gene_ids=np.asarray(cinfo["CovGenes"], dtype=str),
                 cell_ids=np.asarray(ref.obs_names, dtype=str),
                 source_rows=np.asarray(ref.obs["source_row"], dtype=np.int64),
                 zero_groups=groups)
        root_ids = selection(config, "root_ids")
        pairs = selection(config, "pairs")
        if model is None:
            roots = ref.obsm["COVET_SQRT"][root_ids]
            pair_values = np.empty(len(pairs), dtype=np.float64)
            for start in range(0, len(pairs), 64):
                block = pairs[start:start+64]
                diff = (ref.obsm["COVET_SQRT"][block[:, 0]].astype(np.float64)
                        - ref.obsm["COVET_SQRT"][block[:, 1]].astype(np.float64))
                pair_values[start:start+len(block)] = np.einsum("nij,nij->n", diff, diff)
            pair_description = "Direct float64 squared differences of source float32 roots; actual stored graph weights are separately checked."
        else:
            roots = model.roots(root_ids)
            pair_values = model.distances(pairs)
            pair_description = "Existing model.distances with its default accumulation on saved-precision factors; graph search precision recorded separately."
        certified_values = pair_values.copy()
        certified_values[groups[pairs[:, 0]] == groups[pairs[:, 1]]] = 0.
        np.savez(out / "root_checks.npz", root_ids=root_ids, roots=roots,
                 pair_ids=pairs, pair_distances=pair_values,
                 pair_distances_certified=certified_values)
        result["pair_check_description"] = pair_description
        # Validate exact sparse persistence and actual global ID reconstruction.
        restored = sparse.load_npz(out / "graph_certified.npz")
        result["save_load"] = {key: bool(np.array_equal(getattr(graph, key), getattr(restored, key)))
                               for key in ["indptr", "indices", "data"]}
        reloaded_selected, reloaded_error = consume(prior, restored, observed, "cpu")
        result["save_load"]["consumer_identical"] = bool(
            errors["certified"] == reloaded_error and np.array_equal(selected, reloaded_selected))
        diagnostics["contract_root_pair_and_reload_checks_seconds"] = time.perf_counter()-t

        t = time.perf_counter()
        if model is not None and args.repeat == 0:
            save_reference(out / "reference", model, ref, cinfo, groups)
            stored = StoredReference(out / "reference")
            ids = np.asarray(cinfo["ref_indices"])[root_ids[:3]]
            side_roots = stored.roots(ids)
            result["sidecar"] = {
                "saved": True, "memory_mapped": isinstance(stored.model.factors, np.memmap),
                "bounded_roots_identical": bool(np.array_equal(side_roots, model.roots(root_ids[:3]))),
                "bytes": int(sum(path.stat().st_size for path in (out / "reference").rglob("*") if path.is_file())),
                "included_in_primary_graph_timing": False,
            }
            del stored, side_roots
        else:
            result["sidecar"] = {"saved": False, "included_in_primary_graph_timing": False}
        diagnostics["optional_factor_sidecar_seconds"] = time.perf_counter()-t
        result["cuda_full_worker"] = current_cuda(args.device)
        t = time.perf_counter()
        del obj, ref, model, graph, original_graph, roots, restored, live
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        stages["cleanup_seconds"] = time.perf_counter()-t
        result["status"] = "complete" if errors["certified"] is None else "consumer_error"
        measured_stage_total = float(sum(stages.values()))
        result["complete_worker_seconds_before_report"] = time.perf_counter()-WORKER_START
        result["diagnostic_extras_seconds"] = float(sum(diagnostics.values()))
        result["remaining_worker_overhead_seconds"] = (result["complete_worker_seconds_before_report"]
                                                       - measured_stage_total
                                                       - result["diagnostic_extras_seconds"])
        result["complete_primary_seconds"] = (result["complete_worker_seconds_before_report"]
                                               - result["diagnostic_extras_seconds"])
        result["compute_primary_seconds"] = (result["complete_primary_seconds"]
                                              - stages["imports_and_module_load_seconds"]
                                              - stages["cuda_initialization_seconds"])
        result["host_memory_measurement_scope"] = "Guarded process peaks include diagnostic originals and bounded validation/sidecar work; not a separately isolated primary-only peak."
        write(out / "result.json", result)
        print(json.dumps({"tag": tag, "status": result["status"],
                          "primary_seconds": result["complete_primary_seconds"],
                          "worker_seconds": result["complete_worker_seconds_before_report"],
                          "consumer_errors": errors}), flush=True)
        return 0
    except Exception as exc:
        sys.setprofile(None)
        result.update(status="runtime_error", error=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc(),
                      complete_worker_seconds_before_report=time.perf_counter()-WORKER_START)
        write(out / "result.json", result)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config-id", required=True)
    parser.add_argument("--family", choices=["native_full", "packed", "packed_sklearn", "factor64", "factor32"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--attempt", type=int, default=0)
    with threadpool_limits(limits=4):
        sys.exit(run(parser.parse_args()))
