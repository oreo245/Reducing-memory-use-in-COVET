#!/usr/bin/env python3
"""Independently replay the saved S1 PRISM experiment on CPU.

Requires the external paired-data/model archive and the scientific CUDA
environment's dependencies, but performs no training or CUDA computation.
The archive must contain acquisition.json, both original H5AD files, and
run/{source.h5ad,target.h5ad,heldout_truth.npz,graph_*.npz,consumer_*.npy},
plus the 13 run directories with checkpoints and saved outputs. Published
CSV/JSON records are read from --results. Only --output is written.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import zlib

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
import torch


REPOSITORY = Path(__file__).resolve().parents[1]
COMMIT = "bb68591a58f455d0b8be49be6feb94a5633fa24b"
VARIANTS = ("native", "dense", "compact", "auto")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def dense(matrix):
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


def metrics(truth, prediction):
    error = prediction.astype(np.float64) - truth.astype(np.float64)
    pcc, spcc = [], []
    for column in range(truth.shape[1]):
        x, y = truth[:, column], prediction[:, column]
        nonconstant = np.ptp(x) > 0 and np.ptp(y) > 0
        pcc.append(float(pearsonr(x, y).statistic) if nonconstant else np.nan)
        spcc.append(float(spearmanr(x, y).statistic) if nonconstant else np.nan)
    per_feature = {
        "RMSE": np.sqrt(np.mean(error ** 2, axis=0)),
        "MAE": np.mean(np.abs(error), axis=0),
        "PCC": np.asarray(pcc), "SPCC": np.asarray(spcc),
    }
    return {
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAE": float(np.mean(np.abs(error))),
        "mean_feature_PCC": float(np.nanmean(pcc)) if np.isfinite(pcc).any() else None,
        "mean_feature_SPCC": float(np.nanmean(spcc)) if np.isfinite(spcc).any() else None,
    }, per_feature


def metric_error(actual, recorded):
    differences = []
    for key, value in actual.items():
        if value is None:
            if recorded[key] is not None:
                return float("inf")
        else:
            differences.append(abs(value - recorded[key]))
    return max(differences, default=0.)


def independent_context(graph, observed, k=5):
    """Replay CSR selection without importing PRISM's consumer helper."""
    mask = np.zeros(graph.shape[0], dtype=bool)
    mask[observed] = True
    result = []
    for row in range(graph.shape[0]):
        start, end = graph.indptr[row:row + 2]
        columns, weights = graph.indices[start:end], graph.data[start:end]
        valid = (weights != 0) & np.isfinite(weights) & mask[columns] & (columns != row)
        columns, weights = columns[valid], weights[valid]
        if len(columns) < k:
            raise AssertionError(f"Graph row {row} has fewer than {k} observed donors")
        result.append(columns[np.argsort(weights, kind="stable")[:k]])
    return np.asarray(result, dtype=np.int64)


def source_checks(args, manifest):
    # Read the detached checkout's HEAD directly so Windows CPU replay does
    # not depend on Git for Windows. This is checkout metadata verification;
    # the independent source-reference review verifies the public commit.
    git_dir = args.upstream / ".git"
    if git_dir.is_file():
        git_dir = (args.upstream / git_dir.read_text().strip().split(":", 1)[1].strip()).resolve()
    head = (git_dir / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        reference = head[5:]
        loose = git_dir / reference
        if loose.exists():
            head = loose.read_text().strip()
        else:
            packed = (git_dir / "packed-refs").read_text().splitlines()
            head = next(line.split()[0] for line in packed
                        if not line.startswith(("#", "^")) and line.split()[1] == reference)
    checks = {"upstream_checkout_HEAD_matches_pin": head == COMMIT == manifest["upstream"]["commit"]}
    for name, expected in manifest["upstream"]["source_sha256"].items():
        checks[f"upstream_{name}_matches_acquisition_receipt"] = digest(args.upstream / "PRISM" / name) == expected
    checks["upstream_license_matches_receipt"] = (
        digest(args.upstream / "LICENSE") == manifest["upstream"]["license_sha256"])
    return checks


def audit(args):
    work = args.archive / "run"
    manifest = json.loads((args.archive / "acquisition.json").read_text())
    checks = source_checks(args, manifest)
    if not all(checks.values()):
        raise AssertionError("Pinned upstream source verification failed before import")
    sys.path.insert(0, str(args.upstream))
    from PRISM.models import PRISM

    torch.set_num_threads(args.cpu_threads)
    source, target = ad.read_h5ad(work / "source.h5ad"), ad.read_h5ad(work / "target.h5ad")
    with np.load(work / "heldout_truth.npz") as bundle:
        truth, missing, observed, names = [bundle[key] for key in
            ("truth", "missing", "observed", "feature_names")]
    for item in manifest["files"]:
        path = args.archive / item["path"]
        checks[item["path"] + "_sha256_matches_acquisition"] = digest(path) == item["sha256"]
        checks[item["path"] + "_crc32_matches_ZIP_member"] = (
            f"{zlib.crc32(path.read_bytes()):08x}" == item["zip_crc32"])
    rna = ad.read_h5ad(args.archive / "adata_RNA.h5ad")
    adt = ad.read_h5ad(args.archive / "adata_ADT.h5ad")
    checks["original_RNA_shape"] = rna.shape == (3484, 18085)
    checks["original_ADT_shape"] = adt.shape == (3484, 31)
    checks["prepared_paired_ids_identical"] = source.obs_names.equals(target.obs_names)
    checks["raw_RNA_prepared_coordinates_identical"] = np.array_equal(rna.obsm["spatial"], source.obsm["spatial"])
    checks["raw_RNA_prepared_labels_identical"] = (
        rna.obs.loc[source.obs_names, "final_annot"].astype(str).tolist()
        == source.obs["final_annot"].astype(str).tolist())
    checks["heldout_mask_is_released_first_half_of_sorted_x"] = np.array_equal(
        missing, np.argsort(source.obsm["spatial"][:, 1])[:1742])
    checks["observed_and_missing_partition_all_rows"] = np.array_equal(
        np.sort(np.r_[observed, missing]), np.arange(3484)) and not np.intersect1d(observed, missing).size
    checks["target_has_no_named_truth_layer_or_raw"] = (
        not any(key is not None for key in target.layers) and target.raw is None)
    checks["heldout_target_X_is_exact_zero"] = np.count_nonzero(dense(target.X)[missing]) == 0
    checks["observed_target_X_equals_truth"] = np.array_equal(dense(target.X)[observed], truth[observed])
    checks["physical_spatial_graphs_identical"] = source.uns["Spatial_Net"].equals(target.uns["Spatial_Net"])
    adt = adt[source.obs_names].copy()
    counts = dense(adt.X)
    sums = counts.sum(axis=1)
    independently_normalized = np.log1p(
        counts.astype(np.float64) * (10000 / np.where(sums > 0, sums, 1))[:, None]).astype(np.float32)
    # Independent float64 formula and released float32 multiplication have
    # different rounding; 1e-6 is a float32-scale comparison, not bitwise identity.
    checks["raw_ADT_independent_normalization_matches_truth"] = np.allclose(
        independently_normalized, truth, rtol=1e-6, atol=1e-6)

    rna.var_names_make_unique()
    sc.pp.filter_genes(rna, min_cells=10)
    sc.pp.highly_variable_genes(rna, flavor="seurat_v3", n_top_genes=3000)
    selected = rna.var["highly_variable"].to_numpy()
    ranks = rna.var.loc[selected, "highly_variable_rank"].to_numpy(dtype=np.float32)
    sc.pp.normalize_total(rna, target_sum=10000)
    sc.pp.log1p(rna)
    rna = rna[:, selected].copy()
    checks["RNA_HVG_names_independently_reproduced"] = rna.var_names.equals(source.var_names)
    checks["RNA_HVG_ranks_independently_reproduced"] = np.array_equal(
        ranks, source.var["highly_variable_rank"].to_numpy())
    checks["RNA_independent_Scanpy_normalization_matches"] = np.allclose(
        dense(rna.X), dense(source.X), rtol=1e-6, atol=1e-6)
    checks["prior_log_layer_is_exact_float64_cast"] = np.array_equal(
        dense(source.layers["log"]), dense(source.X).astype(np.float64))
    feature_record = json.loads((args.results / "graph_feature_selection.json").read_text())
    selected64 = np.sort(np.argsort(ranks, kind="stable")[:64])
    checks["same_64_ranked_prior_features"] = source.var_names[selected64].tolist() == feature_record["features"]

    contexts, graph_records = {}, {}
    for variant in VARIANTS:
        graph = sp.load_npz(work / f"graph_{variant}.npz").tocsr()
        context = np.load(work / f"consumer_{variant}.npy")
        contexts[variant] = context
        checks[variant + "_CSR_donors_independently_reproduced"] = np.array_equal(
            independent_context(graph, observed), context)
        checks[variant + "_complete_environment_graph_positive_finite"] = (
            graph.shape == (3484, 3484) and graph.nnz == 3484 * 3483
            and np.isfinite(graph.data).all() and (graph.data > 0).all())
        checks[variant + "_all_donors_observed_and_exclude_self"] = (
            context.shape == (3484, 5) and np.isin(context, observed).all()
            and (context != np.arange(3484)[:, None]).all())
        graph_records[variant] = {"nnz": int(graph.nnz), "sha256": digest(work / f"graph_{variant}.npz")}
    checks["all_backends_have_identical_ordered_donors"] = all(
        np.array_equal(contexts[v], contexts["native"]) for v in VARIANTS)

    # Build the neural edge list directly from persisted named physical edges,
    # independently of PRISM's input conversion and training wrappers.
    lookup = {name: i for i, name in enumerate(source.obs_names)}
    spatial = source.uns["Spatial_Net"]
    rows = np.asarray([lookup[name] for name in spatial["Cell1"]])
    columns = np.asarray([lookup[name] for name in spatial["Cell2"]])
    physical = sp.coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(3484, 3484)).tocsr()
    physical = physical + sp.eye(3484, format="csr")
    edge = torch.as_tensor(np.asarray(physical.nonzero()), dtype=torch.long)
    sx = torch.from_numpy(np.asarray(dense(source.X), dtype=np.float32, order="C"))
    tx = torch.from_numpy(np.asarray(dense(target.X), dtype=np.float32, order="C"))
    record_paths = sorted(args.results.glob("*_seed*.json"))
    record_paths.append(args.results / "repeat_validation/native_seed2024_repeat.json")
    records = [(path, json.loads(path.read_text())) for path in record_paths]
    expected = {(v, s, "") for v in VARIANTS for s in (2024, 2025, 2026)} | {("native", 2024, "repeat")}
    checks["exactly_12_primary_runs_and_one_native_repeat"] = len(records) == 13 and {
        (r["variant"], r["seed"], r["run_tag"]) for _, r in records} == expected
    comparison = pd.read_csv(args.results / "comparison.csv")
    run_audits, predictions = [], {}
    source_hash, target_hash = digest(work / "source.h5ad"), digest(work / "target.h5ad")
    mean_baseline, _ = metrics(truth[missing], np.broadcast_to(
        truth[observed].mean(axis=0), truth[missing].shape))
    for record_path, record in records:
        prefix = record_path.stem
        # Resolve relocated archives by run name, rather than the receipt's
        # original workstation-relative artifact_directory.
        artifact = work / prefix
        checkpoint_path = artifact / f"{prefix}_model.pth"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        with np.load(artifact / "outputs.npz") as bundle:
            prediction, embedding = bundle["prediction"], bundle["embedding"]
        predictions[(record["variant"], record["seed"], record["run_tag"])] = prediction
        actual_metrics, actual_features = metrics(truth[missing], prediction[missing])
        feature_table = pd.read_csv(record_path.parent / f"{prefix}_per_feature.csv")
        feature_error = max(float(np.max(np.abs(values - feature_table[name].to_numpy())))
                            for name, values in actual_features.items())
        donors = contexts[record["variant"]]
        donor_baseline, _ = metrics(truth[missing], truth[donors[missing]].mean(axis=1))
        domains = pd.read_csv(artifact / "spatial_domains.csv")
        cluster_metrics = {
            "all_ARI": adjusted_rand_score(domains.reference_label, domains.cluster),
            "all_NMI": normalized_mutual_info_score(domains.reference_label, domains.cluster),
            "heldout_ARI": adjusted_rand_score(domains.reference_label.iloc[missing], domains.cluster.iloc[missing]),
            "heldout_NMI": normalized_mutual_info_score(domains.reference_label.iloc[missing], domains.cluster.iloc[missing]),
        }
        cluster_input = PCA(n_components=30, svd_solver="full").fit_transform(embedding.astype(np.float64))
        mixture = GaussianMixture(n_components=10, covariance_type="tied", random_state=record["seed"],
                                  n_init=5, reg_covar=1e-6)
        clusters = mixture.fit_predict(cluster_input)
        local = np.searchsorted(observed, donors)
        if not np.array_equal(observed[local], donors):
            raise AssertionError("Context donor does not map to an observed target")
        model = PRISM([3000, 512, 32], [31, 512, 32])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        with torch.no_grad():
            values = model(sx, edge, tx, edge, torch.as_tensor(local), torch.as_tensor(observed),
                           torch.ones(3484, dtype=torch.bool))
        cpu_prediction, cpu_base = values[-1].numpy(), values[2].numpy()
        error = cpu_prediction.astype(np.float64) - prediction
        interaction = np.einsum("ni,nj->nij", embedding[:, :32], embedding[:, 32:64]).reshape(3484, -1)
        interaction_pca = PCA(n_components=16, svd_solver="full", random_state=record["seed"]).fit_transform(interaction)
        # PCA component signs are arbitrary, and float32 LAPACK reductions
        # change with BLAS thread count. Compare sign-aligned coordinates by
        # relative Frobenius error, rather than an absolute test near zero.
        saved_interaction = embedding[:, 64:]
        signs = np.where(np.sum(interaction_pca.astype(np.float64) * saved_interaction, axis=0) < 0, -1., 1.)
        aligned_pca = interaction_pca.astype(np.float64) * signs
        pca_relative_error = float(np.linalg.norm(aligned_pca - saved_interaction)
                                   / max(np.linalg.norm(saved_interaction), 1e-30))
        learning = pd.read_csv(record_path.parent / f"{prefix}_learning.csv")
        # Sparse CPU/CUDA reductions have different orders. These tolerances
        # were chosen before replay; exact equality is not asserted.
        run_checks = {
            "checkpoint_and_saved_output_hashes_match": digest(checkpoint_path) == record["checkpoint_sha256"]
                and digest(artifact / "outputs.npz") == record["outputs_sha256"],
            "model_input_hashes_match": source_hash == record["model_input_hashes"]["prepared_source_h5ad"]
                and target_hash == record["model_input_hashes"]["masked_target_h5ad"]
                and hashlib.sha256(donors.tobytes()).hexdigest()
                == record["model_input_hashes"]["ordered_observed_context_global_indices"],
            "all_heldout_scalar_metrics_recomputed": metric_error(actual_metrics, record["heldout_prediction"]) < 1e-12,
            "all_31_ordered_feature_metrics_recomputed": feature_table.feature.tolist() == names.tolist() and feature_error < 1e-12,
            "observed_only_baselines_recomputed": metric_error(mean_baseline, record["observed_mean_baseline"]) < 1e-12
                and metric_error(donor_baseline, record["observed_donor_mean_baseline"]) < 1e-12,
            "domain_metrics_recomputed": metric_error(cluster_metrics, record["integration_domain_recovery"]) < 1e-12,
            "all_3484_cluster_assignments_replayed": np.array_equal(clusters, domains.cluster.to_numpy())
                and mixture.converged_,
            "CPU_checkpoint_prediction_matches_saved_CUDA": np.allclose(cpu_prediction, prediction, rtol=1e-4, atol=1e-5),
            "CPU_checkpoint_base_embedding_matches_saved_CUDA": np.allclose(cpu_base, embedding[:, :64], rtol=1e-4, atol=1e-5),
            "stored_interaction_PCA_recomputed_to_float32_precision": pca_relative_error < 1e-4,
            "loss_and_completed_epoch_log_consistent": float(checkpoint["loss"]) == record["best_training_loss"]
                and abs(float(learning.loss.min()) - float(checkpoint["loss"])) <= 5.01e-5
                and learning.epoch.tolist() == list(range(1, record["epochs_completed"] + 1)),
        }
        if not record["run_tag"]:
            selected_row = comparison[(comparison.variant == record["variant"]) & (comparison.seed == record["seed"])]
            run_checks["published_comparison_row_matches_metrics"] = len(selected_row) == 1 and metric_error(
                actual_metrics, selected_row.iloc[0].to_dict()) < 1e-12
        run_checks = {key: bool(value) for key, value in run_checks.items()}
        row = {
            "run": prefix, "checks": run_checks, "all_checks_passed": all(run_checks.values()),
            "CPU_prediction_max_abs_difference_from_saved_CUDA": float(np.max(np.abs(error))),
            "CPU_prediction_RMSE_from_saved_CUDA": float(np.sqrt(np.mean(error ** 2))),
            "CPU_base_embedding_max_abs_difference_from_saved_CUDA": float(np.max(np.abs(cpu_base - embedding[:, :64]))),
            "sign_aligned_interaction_PCA_relative_Frobenius_error": pca_relative_error,
            "interaction_PCA_bitwise_identical": bool(np.array_equal(interaction_pca, saved_interaction)),
            "scalar_metric_max_abs_error": metric_error(actual_metrics, record["heldout_prediction"]),
            "per_feature_metric_max_abs_error": feature_error,
            "recomputed_heldout_RMSE": actual_metrics["RMSE"],
        }
        run_audits.append(row)
        print(json.dumps({"run": prefix, "all_checks_passed": row["all_checks_passed"]}), flush=True)

    table = pd.read_csv(args.results / "summary.csv").set_index("variant")
    summary_checks = {}
    for variant in VARIANTS:
        group = [r for _, r in records if r["variant"] == variant and not r["run_tag"]]
        aggregates = {key: [r["heldout_prediction"][key] for r in group]
                      for key in ("RMSE", "MAE", "mean_feature_PCC", "mean_feature_SPCC")}
        aggregates.update({key: [r["integration_domain_recovery"][key] for r in group]
                           for key in ("all_ARI", "heldout_ARI")})
        aggregates["training_seconds"] = [r["training_and_inference_seconds"] for r in group]
        aggregates["cuda_peak_allocated_MiB"] = [r["cuda_peak_allocated_bytes"] / 2**20 for r in group]
        for key, values in aggregates.items():
            for statistic, actual in (("mean", np.mean(values)), ("std", np.std(values, ddof=1))):
                summary_checks[f"{variant}_{key}_{statistic}"] = bool(np.isclose(
                    actual, table.loc[variant, f"{key}_{statistic}"], rtol=1e-12, atol=1e-12))
    paired = pd.read_csv(args.results / "paired_differences.csv")
    for _, row in paired.iterrows():
        error = predictions[(row.variant, int(row.seed), "")][missing].astype(np.float64) - predictions[("native", int(row.seed), "")][missing]
        checks[f"{row.variant}_seed{row.seed}_paired_prediction_difference"] = (
            abs(np.sqrt(np.mean(error ** 2)) - row.heldout_prediction_RMSE_vs_native) < 1e-12
            and abs(np.abs(error).max() - row.heldout_prediction_max_absolute_difference) < 1e-12)
    repeat = json.loads((args.results / "cuda_repeat_validation.json").read_text())[0]
    delta = predictions[("native", 2024, "")][missing].astype(np.float64) - predictions[("native", 2024, "repeat")][missing]
    checks["same_seed_repeat_prediction_difference_recomputed"] = (
        abs(np.sqrt(np.mean(delta ** 2)) - repeat["same_backend_same_seed_heldout_prediction_RMSE"]) < 1e-12)
    checks = {key: bool(value) for key, value in checks.items()}
    return {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Independent read-only S1 data, graph, metric, checkpoint inference and clustering replay on CPU; no training",
        "external_archive_required": True,
        "upstream_commit": COMMIT,
        "script_sha256": digest(__file__),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "scipy", "scanpy", "anndata", "torch", "torch-geometric", "scikit-learn")},
        "tolerances": {"independent_float32_normalization": {"rtol": 1e-6, "atol": 1e-6},
                       "CPU_vs_CUDA_checkpoint_inference": {"rtol": 1e-4, "atol": 1e-5},
                       "sign_aligned_interaction_PCA_relative_Frobenius": 1e-4,
                       "recomputed_metrics_absolute": 1e-12,
                       "four_decimal_training_loss_log_absolute": 5.01e-5},
        "independent_Scanpy_normalization_max_abs_difference": float(np.max(np.abs(dense(rna.X) - dense(source.X)))),
        "checks": checks, "graphs": graph_records, "summary_table_checks": summary_checks,
        "runs": run_audits,
        "all_checks_passed": all(checks.values()) and all(summary_checks.values())
            and all(row["all_checks_passed"] for row in run_audits),
        "limits": ["CPU/CUDA inference agreement is numerical, not bitwise.",
                   "Matching saved checkpoints does not replay optimizer updates or prove every training event from a checkpoint alone.",
                   "Sparse graph validation replays observed-donor selection; it does not independently recompute every COVET/AOT distance.",
                   "This one S1 section is not a paper-wide or universal biological-accuracy validation."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="External prism_workflow archive containing inputs and run/")
    parser.add_argument("--upstream", type=Path, required=True, help="Clean pinned external PRISM_Tutorial checkout")
    parser.add_argument("--results", type=Path, default=REPOSITORY / "results/prism_workflow_20261111")
    parser.add_argument("--output", type=Path, required=True, help="New audit JSON output; existing files are not overwritten")
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()
    for name in ("archive", "upstream", "results", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        parser.error("--output already exists; use a new path to preserve the prior receipt")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    with threadpool_limits(limits=args.cpu_threads):
        report = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"all_checks_passed": report["all_checks_passed"], "runs": len(report["runs"])}))
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
