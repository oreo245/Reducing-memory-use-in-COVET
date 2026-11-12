#!/usr/bin/env python3
"""Run the released PRISM neural model on genuine paired spatial RNA/ADT.

The only experimental factor is the COVET/AOT graph implementation. Native
uses the unmodified pinned release; dense, compact and auto use the package
selector. All models use identical paired rows, preprocessing, FOV mask,
spatial graphs, hyperparameters, and matched training seeds. Held-out ADT is
stored separately and removed from every object supplied to training.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

from run_guarded import hold_system_awake, windows_awake_clock

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPOSITORY = Path(__file__).resolve().parents[1]
AWAKE_REQUEST = None


def portable_path(path):
    return Path(os.path.relpath(Path(path).resolve(), REPOSITORY)).as_posix()


def artifact_path(record):
    path = Path(record["artifact_directory"])
    return path if path.is_absolute() else REPOSITORY / path


def timing_start():
    return time.perf_counter(), time.time(), windows_awake_clock()


def timing_finish(start):
    elapsed = time.perf_counter() - start[0]
    wall = time.time() - start[1]
    awake_end = windows_awake_clock()
    awake = awake_end - start[2] if awake_end is not None and start[2] is not None else None
    suspended = max(0., elapsed - awake) if awake is not None else max(0., wall - elapsed)
    return {"elapsed_seconds": elapsed, "wall_seconds": wall,
            "system_awake_elapsed_seconds": awake,
            "estimated_system_suspend_seconds": suspended,
            "timing_valid_no_detected_suspend": suspended < 2,
            "idle_sleep_prevention_request_succeeded": AWAKE_REQUEST}


def jsonable(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(jsonable(value), indent=2, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sync(device):
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def setup(args):
    import torch
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is unavailable; no CPU fallback is permitted")
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Sparse CUDA graph aggregation has no deterministic implementation.
    # Keep released kernels and report matched seeds without a bitwise claim.
    sys.path.insert(0, str(args.upstream.resolve()))
    import PRISM
    manifest = json.loads((args.data / "acquisition.json").read_text())
    for filename, expected in manifest["upstream"]["source_sha256"].items():
        path = args.upstream / "PRISM" / filename
        if digest(path) != expected:
            raise RuntimeError(f"Modified upstream source: {path}")
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = {
        "python": sys.version, "platform": platform.platform(),
        "torch_cuda_runtime": torch.version.cuda,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(torch.device(args.device))
        if str(args.device).startswith("cuda") else None,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("compact-covet", "numpy", "scipy", "scanpy", "anndata", "torch", "torch-geometric", "torch-sparse")},
        "upstream_source_files_verified": True,
        "runner_sha256": digest(__file__),
        "requested_arguments": {key: portable_path(value) if isinstance(value, Path) else value
                                for key, value in vars(args).items()},
        "tf32_enabled": False,
        "idle_sleep_prevention_request_succeeded": AWAKE_REQUEST,
    }
    write_json(args.output / "runtime.json", runtime)
    runtime_suffix = f"_{args.run_tag}" if args.run_tag else ""
    write_json(args.output / f"runtime_{args.phase}{runtime_suffix}.json", runtime)
    return PRISM


def prepare(args, prism):
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp

    acquisition = json.loads((args.data / "acquisition.json").read_text())
    for item in acquisition["files"]:
        if digest(args.data / item["path"]) != item["sha256"]:
            raise RuntimeError(f"Downloaded data changed: {item['path']}")
    rna = ad.read_h5ad(args.data / "adata_RNA.h5ad")
    adt = ad.read_h5ad(args.data / "adata_ADT.h5ad")
    if not rna.obs_names.is_unique or not adt.obs_names.is_unique:
        raise ValueError("Paired location IDs must be unique")
    if set(rna.obs_names) != set(adt.obs_names):
        raise ValueError("RNA and ADT must contain the same paired spatial locations")
    adt = adt[rna.obs_names].copy()
    if not np.allclose(rna.obsm["spatial"], adt.obsm["spatial"]):
        raise ValueError("Paired RNA/ADT spatial coordinates disagree")
    rna.var_names_make_unique()
    adt.var_names_make_unique()
    # Exact upstream Tutorial 2.1 window: first 50% of locations after
    # sorting the helper's x coordinate, spatial[:, 1].
    missing = prism.simulate_missing_sliding(
        adt, spatial_key="spatial", direction="H", missing_width=0.5,
        step_ratio=0.1, step_id=0, label_key="missing", lock_at_end=True,
        plot=False,
    )
    missing = np.asarray(missing, dtype=np.int64)
    observed = np.setdiff1d(np.arange(adt.n_obs), missing)
    rna.obs["missing"] = "1"
    rna, _ = prism.preprocess_omics(
        rna, modality="RNA", min_cells=10, hvgs=args.hvgs,
        data_role="source", compute_pca=False, save_raw_eval=False,
    )
    adt, _ = prism.preprocess_omics(
        adt, modality="ADT", data_role="target", compute_pca=False,
        save_raw_eval=False, save_log_layer=False,
    )
    truth = adt.X.toarray() if sp.issparse(adt.X) else np.asarray(adt.X)
    truth = np.asarray(truth, dtype=np.float32)
    masked = truth.copy()
    masked[missing] = 0
    obs_columns = [column for column in rna.obs if column in
                   ("final_annot", "annotation", "cell_type", "celltype", "label", "missing", "batch")]
    var_columns = [key for key in ("highly_variable", "highly_variable_rank") if key in rna.var]
    source = ad.AnnData(X=sp.csr_matrix(rna.X, dtype=np.float32),
                       obs=rna.obs[obs_columns].copy(), var=rna.var[var_columns].copy())
    source.obsm["spatial"] = np.asarray(rna.obsm["spatial"]).copy()
    source.layers["log"] = source.X.astype(np.float64)
    target = ad.AnnData(X=sp.csr_matrix(masked), obs=pd.DataFrame(index=source.obs_names.copy()),
                       var=pd.DataFrame(index=adt.var_names.copy()))
    target.obs["missing"] = np.where(np.isin(np.arange(target.n_obs), missing), "0", "1")
    target.obsm["spatial"] = source.obsm["spatial"].copy()
    # Current AnnData represents 1-D obsm arrays as a single column. The
    # upstream training API explicitly requires a 1-D mask, restored on read.
    target.obsm["target_mask"] = (~np.isin(np.arange(target.n_obs), missing)).astype(bool)
    prism.Cal_Spatial_Net(source, rad_cutoff=1.5, verbose=False)
    prism.Cal_Spatial_Net(target, rad_cutoff=1.5, verbose=False)
    source.write_h5ad(args.work / "source.h5ad")
    target.write_h5ad(args.work / "target.h5ad")
    np.savez_compressed(args.work / "heldout_truth.npz", truth=truth, missing=missing,
                        observed=observed, feature_names=np.asarray(adt.var_names, dtype=str))
    label_key = args.label_key or next((key for key in
        ("final_annot", "annotation", "cell_type", "celltype", "label") if key in source.obs), None)
    metadata = {
        "dataset": "Human lymph node S1 paired spatial RNA/ADT (official PRISM Tutorial 2.1 inputs)",
        "locations": source.n_obs, "rna_features": source.n_vars, "adt_features": target.n_vars,
        "heldout_locations": len(missing), "observed_locations": len(observed),
        "mask": "upstream simulate_missing_sliding(direction=H, missing_width=0.5, step_ratio=0.1, step_id=0)",
        "preprocessing": "released RNA seurat_v3 HVGs/min_cells10/normalize_total10000/log1p; ADT normalize_total10000/log1p",
        "evaluation_space": "log1p library-size-normalized ADT, target_sum=10000; no inferred raw-count totals claimed",
        "label_key": label_key, "spatial_radius": 1.5,
        "source_spatial_edges": len(source.uns["Spatial_Net"]),
        "upstream": acquisition["upstream"], "data_files": acquisition["files"],
        "leakage_guards": {
            "heldout_target_X_zero_before_training": bool((target.X[missing].nnz == 0)),
            "training_target_has_no_truth_layers": not any(key is not None for key in target.layers),
            "training_target_raw_absent": target.raw is None,
            "source_prior_uses_RNA_only": True,
            "heldout_target_not_used_for_model_selection": True,
            "checkpoint_selection": "released observed-cell training loss; fixed epoch budget and early-stop settings",
        },
    }
    write_json(args.work / "preparation.json", metadata)
    write_json(args.output / "preparation.json", metadata)
    print(json.dumps({key: metadata[key] for key in ("locations", "rna_features", "adt_features", "heldout_locations", "label_key")}), flush=True)


def load_inputs(args):
    import anndata as ad
    import numpy as np
    source = ad.read_h5ad(args.work / "source.h5ad")
    target = ad.read_h5ad(args.work / "target.h5ad")
    # Bypass AnnData's 2-D obsm coercion to meet the released 1-D mask API.
    target.obsm._data["target_mask"] = np.asarray(target.obsm["target_mask"]).reshape(-1)
    return source, target


def build_graphs(args, prism):
    import numpy as np
    import scipy.sparse as sp
    import torch
    from covet_compact.selection import compute_selected_graph
    prior = importlib.import_module("PRISM.prior")

    source, target = load_inputs(args)
    # Fix the feature set before either backend allocates a representation;
    # retain 3,000 RNA features for neural training. Upstream HVG selection
    # can otherwise choose a different count when annotations are absent.
    count = min(args.covet_genes, source.n_vars)
    if "highly_variable_rank" in source.var:
        selected_columns = np.sort(np.argsort(source.var["highly_variable_rank"].to_numpy(), kind="stable")[:count])
        selection_method = f"top {count} from the released full-feature seurat_v3 RNA HVG ranking"
    else:
        selected_columns = np.arange(count)
        selection_method = f"first {count} preselected RNA HVGs in original feature order"
    graph_source = source[:, selected_columns].copy()
    write_json(args.output / "graph_feature_selection.json", {
        "method": selection_method, "count": graph_source.n_vars,
        "features": graph_source.var_names.to_numpy(), "training_RNA_features": source.n_vars,
        "full_environment_graph": "all n-1 reference neighbors retained before the common certified-zero policy",
        "zero_policy": "same external certified-identical-centered-outer-terms rule on native and selected backends",
    })
    truth = np.load(args.work / "heldout_truth.npz")
    observed = truth["observed"]
    summaries, consumers = {}, {}
    for variant in args.variants:
        torch.cuda.empty_cache() if str(args.device).startswith("cuda") else None
        if str(args.device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(args.device)
        sync(args.device)
        start = timing_start()
        if variant == "native":
            working, reference, info = prism.compute_covet(
                graph_source.copy(), k_spatial=args.k_spatial, covet_gene_num=graph_source.n_vars,
                batch_key=-1, use_layer="log", copy_when_complete=True, verbose=False,
            )
            working, reference, aot_info = prism.compute_aot(
                working, reference, k_env=None, device=args.device,
                use_chunking=True, chunk_size=args.graph_chunk,
                store_neighbor_index=False, verbose=False,
            )
            from prism_zero_contract import certificate_from_reference, apply_certified_zero_contract
            groups = certificate_from_reference(reference, prior, info, use_layer="log")
            original_nonzero = working.obsp["aot_distances"].nnz
            zero_info = apply_certified_zero_contract(
                working, reference, prior, groups, store_neighbor_index=False,
            )
            info = {"implementation": "unmodified upstream compute_covet + compute_aot", "covet": info,
                    "aot": {k: v for k, v in aot_info.items() if k not in ("neighbor_indices", "neighbor_distances")},
                    "common_external_zero_policy": {k: v for k, v in zero_info.items() if not k.startswith("neighbor_")},
                    "native_stored_candidates_before_common_zero_policy": original_nonzero}
            model = None
        else:
            working, reference, model, info = compute_selected_graph(
                graph_source.copy(), prior, mode=variant, device=args.device,
                dtype=args.dtype, k_spatial=args.k_spatial,
                covet_gene_num=graph_source.n_vars, k_env=None,
                batch_key=-1, chunk_size=args.graph_chunk,
                query_chunk=args.query_chunk, database_chunk=args.database_chunk,
            )
        sync(args.device)
        timing = timing_finish(start)
        elapsed = timing["elapsed_seconds"]
        graph = working.obsp["aot_distances"].tocsr(copy=True)
        graph.eliminate_zeros()
        topk, observed_tensor = prism.prepare_similarity_subset(
            graph, observed, args.k_top, device="cpu", verbose=False,
        )
        consumers[variant] = observed_tensor.numpy()[topk.numpy()]
        sp.save_npz(args.work / f"graph_{variant}.npz", graph)
        np.save(args.work / f"consumer_{variant}.npy", consumers[variant])
        # Omit N-by-N and repeated neighbor vectors from the review JSON.
        info = {key: value for key, value in info.items() if key not in
                ("neighbor_indices", "neighbor_distances", "spatial_neighbors", "ref_indices")}
        summaries[variant] = {"seconds": elapsed, "nnz": graph.nnz,
                              "timing_quality": timing,
                              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device)
                              if str(args.device).startswith("cuda") else None,
                              "diagnostics": info}
        print(json.dumps({"graph": variant, "seconds": elapsed, "nnz": graph.nnz}), flush=True)
        del graph, working, reference, model
        gc.collect()
    baseline = consumers.get("native", consumers[args.variants[0]])
    for variant, neighbors in consumers.items():
        intersection = np.asarray([len(set(a) & set(b)) for a, b in zip(baseline, neighbors)])
        summaries[variant]["consumer_vs_native"] = {
            "ordered_row_match_fraction": float(np.all(baseline == neighbors, axis=1).mean()),
            "set_row_match_fraction": float((intersection == baseline.shape[1]).mean()),
            "mean_neighbor_overlap_fraction": float((intersection / baseline.shape[1]).mean()),
            "minimum_neighbor_overlap_fraction": float((intersection / baseline.shape[1]).min()),
        }
    write_json(args.output / "graphs.json", summaries)


def prediction_metrics(truth, prediction):
    import numpy as np
    from scipy.stats import pearsonr, spearmanr
    errors = np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    pcc, spcc = [], []
    for column in range(truth.shape[1]):
        a, b = truth[:, column], prediction[:, column]
        valid = np.ptp(a) > 0 and np.ptp(b) > 0
        pcc.append(float(pearsonr(a, b).statistic) if valid else np.nan)
        spcc.append(float(spearmanr(a, b).statistic) if valid else np.nan)
    per_feature = {"RMSE": np.sqrt(np.mean(errors ** 2, axis=0)),
                   "MAE": np.mean(np.abs(errors), axis=0), "PCC": np.asarray(pcc), "SPCC": np.asarray(spcc)}
    summary = {"RMSE": float(np.sqrt(np.mean(errors ** 2))), "MAE": float(np.mean(np.abs(errors))),
               "mean_feature_PCC": float(np.nanmean(pcc)) if np.isfinite(pcc).any() else np.nan,
               "mean_feature_SPCC": float(np.nanmean(spcc)) if np.isfinite(spcc).any() else np.nan,
               "constant_or_undefined_PCC_features": int(np.sum(~np.isfinite(pcc))),
               "finite_predictions": bool(np.isfinite(prediction).all())}
    return summary, per_feature


def train(args, prism):
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import torch
    from sklearn.mixture import GaussianMixture
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    source, target = load_inputs(args)
    archive = np.load(args.work / "heldout_truth.npz")
    truth, missing, observed = archive["truth"], archive["missing"], archive["observed"]
    if target.X[missing].nnz or any(key is not None for key in target.layers) or target.raw is not None:
        raise RuntimeError("Held-out targets leaked into the object supplied for training")
    preparation = json.loads((args.work / "preparation.json").read_text())
    label_key = preparation["label_key"]
    training_module = importlib.import_module("PRISM.training")
    original_tqdm = training_module.tqdm
    # AnnData >=0.12 coerces a row vector in obsm to shape (N,1), including
    # while train_PRISM makes its internal copy. Restore the exact original
    # row mask at the upstream API boundary; the model/loss are unchanged.
    original_prepare_mask = training_module.prepare_target_mask

    def compatible_prepare_mask(adata, *positional, **kwargs):
        for key in ("target_mask", "protein_mask", "adt_mask", "rna_mask", "atac_mask", "metabolomics_mask"):
            if key in adata.obsm:
                value = np.asarray(adata.obsm[key])
                if value.shape == (adata.n_obs, 1):
                    adata.obsm._data[key] = value.reshape(-1)
        return original_prepare_mask(adata, *positional, **kwargs)

    training_module.prepare_target_mask = compatible_prepare_mask
    for variant in args.variants:
        graph = sp.load_npz(args.work / f"graph_{variant}.npz")
        for seed in args.seeds:
            prefix = f"{variant}_seed{seed}" + (f"_{args.run_tag}" if args.run_tag else "")
            record_path = args.output / f"{prefix}.json"
            if args.resume and record_path.exists():
                print(f"Already complete: {prefix}", flush=True)
                continue
            output = args.work / prefix
            output.mkdir(parents=True, exist_ok=True)
            progress = []

            def recording_tqdm(*positional, **kwargs):
                bar = original_tqdm(*positional, **kwargs)
                original_postfix = bar.set_postfix

                def record(values, **other):
                    progress.append({"epoch": len(progress) + 1, **values})
                    return original_postfix(values, **other)
                bar.set_postfix = record
                return bar

            training_module.tqdm = recording_tqdm
            if str(args.device).startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(args.device)
            sync(args.device)
            start = timing_start()
            try:
                src_out, tgt_out = prism.train_PRISM(
                    source, target, graph, k_top=args.k_top, hidden_dims=[512, 32],
                    n_epochs=args.epochs, lr=1e-3, random_seed=seed,
                    patience=args.patience, min_epochs=args.min_epochs,
                    center_drop_rate=0.1, noise=0.0, interaction_pca=True,
                    interaction_pca_components=16, save_loss=True,
                    save_result_files=False, load_model_path=None,
                    output_dir=str(output), file_prefix=prefix,
                    device=torch.device(args.device), verbose=True,
                )
            finally:
                training_module.tqdm = original_tqdm
            sync(args.device)
            timing = timing_finish(start)
            elapsed = timing["elapsed_seconds"]
            prediction = np.asarray(tgt_out.obsm["PRISM_tgt_pred"])
            embedding = np.asarray(src_out.obsm["PRISM_emb"])
            heldout_metrics, per_feature = prediction_metrics(truth[missing], prediction[missing])
            mean_baseline = np.broadcast_to(truth[observed].mean(axis=0), truth[missing].shape)
            baseline_metrics, _ = prediction_metrics(truth[missing], mean_baseline)
            consumer = np.load(args.work / f"consumer_{variant}.npy")
            if not np.isin(consumer, observed).all():
                raise RuntimeError("A held-out ADT location was selected as a training donor")
            donor_prediction = truth[consumer[missing]].mean(axis=1)
            donor_metrics, _ = prediction_metrics(truth[missing], donor_prediction)
            integration = {}
            if label_key:
                labels = source.obs[label_key].astype(str).to_numpy()
                valid = ~source.obs[label_key].isna().to_numpy()
                cluster_count = len(np.unique(labels[valid]))
                cluster_pcs = min(30, embedding.shape[1], embedding.shape[0] - 1)
                cluster_input = PCA(n_components=cluster_pcs, svd_solver="full").fit_transform(
                    np.asarray(embedding, dtype=np.float64))
                mixture = GaussianMixture(n_components=cluster_count, covariance_type="tied",
                                          random_state=seed, n_init=5, reg_covar=1e-6)
                clusters = mixture.fit_predict(cluster_input)
                integration = {"method": "sklearn float64 PCA30 + GaussianMixture tied covariance, n_init=5, reg_covar=1e-6",
                               "label_key": label_key, "clusters": cluster_count,
                               "clustering_converged": bool(mixture.converged_),
                               "all_ARI": adjusted_rand_score(labels[valid], clusters[valid]),
                               "all_NMI": normalized_mutual_info_score(labels[valid], clusters[valid]),
                               "heldout_ARI": adjusted_rand_score(labels[missing], clusters[missing]),
                               "heldout_NMI": normalized_mutual_info_score(labels[missing], clusters[missing])}
                pd.DataFrame({"location": source.obs_names, "reference_label": labels,
                              "cluster": clusters, "heldout": np.isin(np.arange(source.n_obs), missing)}).to_csv(
                                  output / "spatial_domains.csv", index=False)
            np.savez_compressed(output / "outputs.npz", prediction=prediction, embedding=embedding)
            pd.DataFrame({"feature": archive["feature_names"], **per_feature}).to_csv(
                args.output / f"{prefix}_per_feature.csv", index=False)
            pd.DataFrame(progress).to_csv(args.output / f"{prefix}_learning.csv", index=False)
            metrics = {
                "variant": variant, "seed": seed, "device": args.device,
                "run_tag": args.run_tag,
                "training_and_inference_seconds": elapsed,
                "timing_quality": timing,
                "epochs_completed": len(progress), "epoch_limit": args.epochs,
                "early_stopped": len(progress) < args.epochs,
                "best_training_loss": float(tgt_out.uns["PRISM_loss"]),
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device)
                if str(args.device).startswith("cuda") else None,
                "heldout_prediction": heldout_metrics,
                "observed_mean_baseline": baseline_metrics,
                "observed_donor_mean_baseline": donor_metrics,
                "anndata_row_mask_compatibility_shim": True,
                "integration_domain_recovery": integration,
                "checkpoint_sha256": digest(output / f"{prefix}_model.pth"),
                "outputs_sha256": digest(output / "outputs.npz"),
                "heldout_predictions_used_for_stopping": False,
                "model_input_hashes": {
                    "prepared_source_h5ad": digest(args.work / "source.h5ad"),
                    "masked_target_h5ad": digest(args.work / "target.h5ad"),
                    "ordered_observed_context_global_indices": hashlib.sha256(consumer.tobytes()).hexdigest(),
                },
                "bitwise_cuda_determinism_guaranteed": False,
                "artifact_directory": portable_path(output),
            }
            write_json(record_path, metrics)
            print(json.dumps(jsonable(metrics)), flush=True)
            del src_out, tgt_out, embedding, prediction
            gc.collect()
    training_module.prepare_target_mask = original_prepare_mask


def compare(args):
    import numpy as np
    import pandas as pd
    records = [json.loads(p.read_text()) for p in sorted(args.output.glob("*_seed*.json"))]
    records = [record for record in records if record.get("variant") in args.variants
               and record.get("seed") in args.seeds and record.get("run_tag", "") == args.run_tag]
    if not records:
        raise RuntimeError("No completed training records to compare")
    keys = [(record["variant"], record["seed"]) for record in records]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate variant/seed records; separate validation runs into their own directory")
    rows = [{"variant": r["variant"], "seed": r["seed"], "epochs": r["epochs_completed"],
             "training_seconds": r["training_and_inference_seconds"]
             if r.get("timing_quality", {}).get("timing_valid_no_detected_suspend", False) else float("nan"),
             "timing_valid_no_detected_suspend": r.get("timing_quality", {}).get("timing_valid_no_detected_suspend", False),
             "cuda_peak_allocated_MiB": r["cuda_peak_allocated_bytes"] / 2**20
             if r["cuda_peak_allocated_bytes"] else None,
             **r["heldout_prediction"], **r["integration_domain_recovery"]} for r in records]
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "comparison.csv", index=False)
    numeric = [key for key in ("RMSE", "MAE", "mean_feature_PCC", "mean_feature_SPCC", "all_ARI",
                              "heldout_ARI", "training_seconds", "cuda_peak_allocated_MiB") if key in frame]
    summary = frame.groupby("variant")[numeric].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary.to_csv(args.output / "summary.csv", index_label="variant")
    archive = np.load(args.work / "heldout_truth.npz")
    missing = archive["missing"]
    by_key = {(r["variant"], r["seed"]): r for r in records}
    differences = []
    for seed in args.seeds:
        baseline_key = ("native", seed)
        if baseline_key not in by_key:
            continue
        native = np.load(artifact_path(by_key[baseline_key]) / "outputs.npz")
        for variant in args.variants:
            if (variant, seed) not in by_key:
                continue
            output = np.load(artifact_path(by_key[(variant, seed)]) / "outputs.npz")
            error = np.asarray(output["prediction"][missing], dtype=np.float64) - native["prediction"][missing]
            differences.append({"variant": variant, "seed": seed,
                                "heldout_prediction_RMSE_vs_native": float(np.sqrt(np.mean(error ** 2))),
                                "heldout_prediction_max_absolute_difference": float(np.abs(error).max()),
                                "heldout_RMSE_change_vs_native": by_key[(variant, seed)]["heldout_prediction"]["RMSE"]
                                - by_key[baseline_key]["heldout_prediction"]["RMSE"],
                                "mean_PCC_change_vs_native": by_key[(variant, seed)]["heldout_prediction"]["mean_feature_PCC"]
                                - by_key[baseline_key]["heldout_prediction"]["mean_feature_PCC"]})
    pd.DataFrame(differences).to_csv(args.output / "paired_differences.csv", index=False)
    repeat_directory = args.repeat_directory or args.output / "repeat_validation"
    repeat_differences = []
    if repeat_directory.exists():
        for path in sorted(repeat_directory.glob("*_seed*.json")):
            repeated = json.loads(path.read_text())
            key = (repeated["variant"], repeated["seed"])
            if key not in by_key:
                continue
            original = by_key[key]
            a = np.load(artifact_path(original) / "outputs.npz")["prediction"][missing]
            b = np.load(artifact_path(repeated) / "outputs.npz")["prediction"][missing]
            repeat_differences.append({
                "variant": key[0], "seed": key[1],
                "same_backend_same_seed_heldout_prediction_RMSE": float(np.sqrt(np.mean((a.astype(np.float64) - b) ** 2))),
                "same_backend_same_seed_max_absolute_difference": float(np.max(np.abs(a - b))),
                "primary_epochs": original["epochs_completed"], "repeat_epochs": repeated["epochs_completed"],
                "heldout_RMSE_change": repeated["heldout_prediction"]["RMSE"] - original["heldout_prediction"]["RMSE"],
                "interpretation": "same-backend CUDA repeat provides an empirical variability reference; graph effects are not isolated by matched seeds alone",
            })
    write_json(args.output / "cuda_repeat_validation.json", repeat_differences)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["pdf.fonttype"] = 42
    palette = {"native": "#718096", "dense": "#32669a", "compact": "#147d82", "auto": "#ba821b"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for ax, metric, label in zip(axes, ("RMSE", "mean_feature_PCC", "training_seconds"),
                                 ("Held-out ADT RMSE (lower is better)", "Mean protein PCC (higher is better)", "Training + inference seconds")):
        for i, variant in enumerate(args.variants):
            values = frame.loc[frame.variant == variant, metric].dropna().to_numpy()
            if not len(values):
                continue
            ax.vlines(i, values.min(), values.max(), color=palette[variant], alpha=.45, lw=2)
            positions = np.linspace(i - .07, i + .07, len(values)) if len(values) > 1 else [i]
            ax.scatter(positions, values, color=palette[variant], s=38, edgecolors="white", linewidths=.4, zorder=4)
            ax.plot([i - .18, i + .18], [values.mean()] * 2, color="#152e45", lw=2)
        ax.set_xticks(range(len(args.variants)), args.variants)
        ax.set_title(label, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].axhline(records[0]["observed_mean_baseline"]["RMSE"], color="#777777", ls="--", lw=1,
                   label="Observed global mean")
    for i, variant in enumerate(args.variants):
        group = [record for record in records if record["variant"] == variant]
        if group:
            for ax, metric in ((axes[0], "RMSE"), (axes[1], "mean_feature_PCC")):
                value = group[0]["observed_donor_mean_baseline"][metric]
                ax.scatter([i], [value], marker="_", s=200, color="#b56b14",
                           label="Observed donor mean" if i == 0 else None, zorder=3)
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].legend(fontsize=7, frameon=False)
    fig.suptitle("Full PRISM · paired spatial RNA/ADT · points = training seeds, bars = observed range", fontsize=11)
    fig.savefig(args.output / "comparison.png", dpi=180)
    fig.savefig(args.output / "comparison.svg")
    fig.savefig(args.output / "comparison.pdf")
    plt.close(fig)
    # Display one named protein over the actual held-out spatial locations.
    # A shared color scale makes differences between methods inspectable.
    import anndata as ad
    source = ad.read_h5ad(args.work / "source.h5ad")
    names = archive["feature_names"].tolist()
    protein = "CD3E" if "CD3E" in names else names[0]
    protein_column = names.index(protein)
    seed = min(r["seed"] for r in records)
    panels = [("Held-out truth", archive["truth"][missing, protein_column])]
    for variant in args.variants:
        if (variant, seed) in by_key:
            output = np.load(artifact_path(by_key[(variant, seed)]) / "outputs.npz")
            panels.append((variant, output["prediction"][missing, protein_column]))
    coords = source.obsm["spatial"][missing]
    lower = min(float(np.min(values)) for _, values in panels)
    upper = max(float(np.max(values)) for _, values in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.3), constrained_layout=True)
    for ax, (title, values) in zip(np.atleast_1d(axes), panels):
        scatter = ax.scatter(coords[:, 1], coords[:, 0], c=values, cmap="viridis", s=5,
                             vmin=lower, vmax=upper, linewidths=0)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_axis_off()
    fig.colorbar(scatter, ax=np.atleast_1d(axes).tolist(), shrink=.65, label="log-normalized ADT")
    fig.suptitle(f"{protein}: {len(missing):,} held-out spatial locations · seed {seed}", fontsize=12)
    fig.savefig(args.output / "heldout_CD3E.png", dpi=180)
    fig.savefig(args.output / "heldout_CD3E.svg")
    fig.savefig(args.output / "heldout_CD3E.pdf")
    plt.close(fig)
    print(frame[[key for key in ("variant", "seed", "epochs", "RMSE", "mean_feature_PCC", "all_ARI", "training_seconds") if key in frame]].to_string(index=False), flush=True)


def main():
    global AWAKE_REQUEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", "graphs", "train", "compare", "all"), default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variants", nargs="+", choices=("native", "dense", "compact", "auto"), default=["native", "dense", "compact", "auto"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024, 2025, 2026])
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--hvgs", type=int, default=3000)
    parser.add_argument("--covet-genes", type=int, default=64)
    parser.add_argument("--k-spatial", type=int, default=6)
    parser.add_argument("--k-top", type=int, default=5)
    parser.add_argument("--graph-chunk", type=int, default=256)
    parser.add_argument("--query-chunk", type=int, default=8)
    parser.add_argument("--database-chunk", type=int, default=4096)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--label-key")
    parser.add_argument("--run-tag", default="", help="Unique artifact suffix for diagnostics or CUDA-repeat controls")
    parser.add_argument("--repeat-directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.upstream = args.upstream or args.data / "PRISM_Tutorial"
    if len(set(args.variants)) != len(args.variants):
        parser.error("Variants must be unique")
    if args.epochs < 1 or args.k_top < 1:
        parser.error("Epoch and top-k counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    AWAKE_REQUEST = hold_system_awake(True)
    process_start = timing_start()
    suffix = "_" + args.run_tag if args.run_tag else ""
    try:
        prism = setup(args)
        if args.phase in ("prepare", "all"):
            prepare(args, prism)
        if args.phase in ("graphs", "all"):
            build_graphs(args, prism)
        if args.phase in ("train", "all"):
            train(args, prism)
        if args.phase in ("compare", "all"):
            compare(args)
    except BaseException as error:
        write_json(args.output / f"failure_{args.phase}{suffix}.json", {
            "exception_type": type(error).__name__, "message": str(error),
            "timing_quality": timing_finish(process_start),
        })
        raise
    finally:
        write_json(args.output / f"process_{args.phase}{suffix}.json", timing_finish(process_start))
        hold_system_awake(False)


if __name__ == "__main__":
    main()
