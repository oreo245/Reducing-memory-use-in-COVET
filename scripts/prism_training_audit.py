#!/usr/bin/env python3
"""Independently audit saved S1 full-PRISM inputs, checkpoints and predictions.

No training or CUDA computation is performed. Checkpoints are loaded on CPU
with weights_only=True; held-out RMSE is recomputed from persisted predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch


REPOSITORY = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    args = parser.parse_args()
    args.work, args.results = args.work.resolve(), args.results.resolve()
    args.upstream = args.upstream or args.work.parent / "PRISM_Tutorial"
    source = ad.read_h5ad(args.work / "source.h5ad")
    target = ad.read_h5ad(args.work / "target.h5ad")
    truth_bundle = np.load(args.work / "heldout_truth.npz")
    truth, missing, observed = truth_bundle["truth"], truth_bundle["missing"], truth_bundle["observed"]
    variants = ("native", "dense", "compact", "auto")
    contexts = {variant: np.load(args.work / f"consumer_{variant}.npy") for variant in variants}
    feature_record = json.loads((args.results / "graph_feature_selection.json").read_text())
    selected = np.sort(np.argsort(source.var["highly_variable_rank"].to_numpy(), kind="stable")[:64])
    input_checks = {
        "paired_ids_identical": source.obs_names.equals(target.obs_names),
        "paired_spatial_coordinates_identical": bool(np.array_equal(source.obsm["spatial"], target.obsm["spatial"])),
        "observed_and_heldout_disjoint": not bool(np.intersect1d(missing, observed).size),
        "mask_covers_all_locations": bool(np.array_equal(np.sort(np.r_[missing, observed]), np.arange(source.n_obs))),
        "released_horizontal_window_matches_missing_rows": bool(np.array_equal(missing, np.argsort(source.obsm["spatial"][:, 1])[:1742])),
        "heldout_target_training_X_is_zero": target.X[missing].nnz == 0,
        "heldout_truth_has_nonzero_measurements": bool(np.count_nonzero(truth[missing])),
        "target_has_no_named_layers": not any(key is not None for key in target.layers),
        "target_raw_absent": target.raw is None,
        "mask_matches_observed_locations": bool(np.array_equal(np.asarray(target.obsm["target_mask"]).reshape(-1), np.isin(np.arange(target.n_obs), observed))),
        "all_context_donors_observed": all(bool(np.isin(value, observed).all()) for value in contexts.values()),
        "all_contexts_have_exact_3484_by_5_shape": all(value.shape == (3484, 5) for value in contexts.values()),
        "all_contexts_identical_ordered": all(bool(np.array_equal(value, contexts["native"])) for value in contexts.values()),
        "all_contexts_exclude_self": all(bool((value != np.arange(source.n_obs)[:, None]).all()) for value in contexts.values()),
        "spatial_graphs_identical": source.uns["Spatial_Net"].equals(target.uns["Spatial_Net"]),
        "RNA_and_observed_ADT_finite": bool(np.isfinite(source.X.data).all() and np.isfinite(target.X.data).all()),
        "all_3000_RNA_HVGs_retained_for_training": bool(source.var["highly_variable"].all()) and source.n_vars == 3000,
        "prior_uses_exact_same_64_ranked_HVGs": source.var_names[selected].tolist() == feature_record["features"],
    }
    input_audit = {
        "checks": input_checks, "all_checks_passed": all(input_checks.values()),
        "source_shape": list(source.shape), "target_shape": list(target.shape),
        "heldout_locations": len(missing), "observed_locations": len(observed),
        "source_spatial_edges": len(source.uns["Spatial_Net"]),
        "target_spatial_edges": len(target.uns["Spatial_Net"]),
        "source_log_dtype": str(source.layers["log"].dtype),
        "context_hashes": {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in contexts.items()},
        "reviewed_released_training_contract": {
            "distance_weights_used_after_context_selection": False,
            "target_loss": "only observed rows; held-out rows excluded from target reconstruction and prediction losses",
            "source_domain_labels_used_by_training": False,
            "source": "PRISM/training.py and PRISM/models.py at bb68591a58f455d0b8be49be6feb94a5633fa24b",
        },
    }
    write_json(args.results / "input_audit.json", input_audit)
    if not input_audit["all_checks_passed"]:
        raise AssertionError("Prepared input audit failed")
    preparation = json.loads((args.results / "preparation.json").read_text())
    upstream_checks = {
        filename: digest(args.upstream / "PRISM" / filename) == expected
        for filename, expected in preparation["upstream"]["source_sha256"].items()
    }
    upstream_checks["LICENSE"] = digest(args.upstream / "LICENSE") == preparation["upstream"]["license_sha256"]
    if not all(upstream_checks.values()):
        raise AssertionError("The released upstream source or license changed")
    records = [(path, json.loads(path.read_text())) for path in sorted(args.results.glob("*_seed*.json"))]
    primary_keys = {(record["variant"], record["seed"]) for _, record in records}
    expected_keys = {(variant, seed) for variant in variants for seed in (2024, 2025, 2026)}
    if primary_keys != expected_keys or len(records) != 12 or any(record["run_tag"] for _, record in records):
        raise AssertionError("Expected exactly 12 untagged primary runs: four backends and three seeds")
    repeat_path = args.results / "repeat_validation/native_seed2024_repeat.json"
    repeat = json.loads(repeat_path.read_text())
    if (repeat.get("variant"), repeat.get("seed"), repeat.get("run_tag")) != ("native", 2024, "repeat"):
        raise AssertionError("Repeat contents must identify native seed 2024 with run_tag=repeat")
    records.append((repeat_path, repeat))
    protocols = {
        "primary": json.loads((args.results / "runtime_train.json").read_text())["requested_arguments"],
        "repeat": json.loads((args.results / "repeat_validation/runtime_train_repeat.json").read_text())["requested_arguments"],
    }
    expected_protocol = {"epochs": 1000, "min_epochs": 50, "patience": 20, "dtype": "float32",
                         "k_top": 5, "k_spatial": 6, "covet_genes": 64, "hvgs": 3000}
    protocol_checks = {
        name: all(values.get(key) == expected for key, expected in expected_protocol.items())
        for name, values in protocols.items()
    }
    protocol_checks["primary_modes_seeds_and_tag"] = (protocols["primary"]["variants"] == list(variants)
        and protocols["primary"]["seeds"] == [2024, 2025, 2026] and protocols["primary"]["run_tag"] == "")
    protocol_checks["repeat_mode_seed_and_tag"] = (protocols["repeat"]["variants"] == ["native"]
        and protocols["repeat"]["seeds"] == [2024] and protocols["repeat"]["run_tag"] == "repeat")
    if not all(protocol_checks.values()):
        raise AssertionError(("Recorded runtime protocol differs", protocol_checks))
    source_digest, target_digest = digest(args.work / "source.h5ad"), digest(args.work / "target.h5ad")
    audits = []
    for record_path, record in records:
        artifact = REPOSITORY / record["artifact_directory"]
        tag = "_" + record["run_tag"] if record["run_tag"] else ""
        prefix = f"{record['variant']}_seed{record['seed']}{tag}"
        output_path = artifact / "outputs.npz"
        checkpoint_path = artifact / f"{prefix}_model.pth"
        with np.load(output_path) as arrays:
            prediction, embedding = arrays["prediction"], arrays["embedding"]
        error = prediction[missing].astype(np.float64) - truth[missing].astype(np.float64)
        rmse = float(np.sqrt(np.mean(error ** 2)))
        features = pd.read_csv(record_path.parent / f"{prefix}_per_feature.csv")
        learning = pd.read_csv(record_path.parent / f"{prefix}_learning.csv")
        domains = pd.read_csv(artifact / "spatial_domains.csv")
        saved_mask = domains["heldout"].astype(str).str.lower().map({"true": True, "false": False})
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        checks = {
            "prediction_shape_is_3484_by_31": prediction.shape == (3484, 31),
            "embedding_shape_is_3484_by_80": embedding.shape == (3484, 80),
            "prediction_and_embedding_finite": bool(np.isfinite(prediction).all() and np.isfinite(embedding).all()),
            "heldout_RMSE_recomputed_from_saved_predictions": abs(rmse - record["heldout_prediction"]["RMSE"]) < 1e-12,
            "output_digest_matches": digest(output_path) == record["outputs_sha256"],
            "checkpoint_digest_matches": digest(checkpoint_path) == record["checkpoint_sha256"],
            "checkpoint_loss_matches_report": float(checkpoint["loss"]) == record["best_training_loss"],
            "full_3000_RNA_input_model_trained": tuple(checkpoint["state_dict"]["en_src_conv1.lin_src"].shape) == (3000, 512),
            "full_31_ADT_input_model_trained": tuple(checkpoint["state_dict"]["en_tgt_conv1.lin_src"].shape) == (31, 512),
            "feature_metrics_cover_all_31_ordered_proteins": features["feature"].tolist() == truth_bundle["feature_names"].tolist(),
            "learning_curve_covers_reported_epochs": learning["epoch"].tolist() == list(range(1, record["epochs_completed"] + 1)),
            "learning_losses_finite": bool(np.isfinite(learning[["loss", "tgt_pre"]].to_numpy(dtype=float)).all()),
            "domain_assignments_cover_all_locations": len(domains) == 3484 and domains["location"].is_unique,
            "domain_assignments_mark_1742_heldout_locations": int(saved_mask.sum()) == 1742,
            "domain_locations_match_input_row_order": domains["location"].tolist() == source.obs_names.tolist(),
            "domain_heldout_mask_matches_input_rows": bool(saved_mask.notna().all() and np.array_equal(saved_mask.to_numpy(), np.isin(np.arange(source.n_obs), missing))),
            "domain_reference_labels_match_input_rows": domains["reference_label"].astype(str).tolist() == source.obs[record["integration_domain_recovery"]["label_key"]].astype(str).tolist(),
            "clustering_converged": record["integration_domain_recovery"]["clustering_converged"],
            "timing_not_suspended": record["timing_quality"]["timing_valid_no_detected_suspend"],
            "GPU_execution_requested": record["device"].startswith("cuda"),
            "source_input_digest_unchanged": source_digest == record["model_input_hashes"]["prepared_source_h5ad"],
            "masked_target_input_digest_unchanged": target_digest == record["model_input_hashes"]["masked_target_h5ad"],
            "context_input_digest_unchanged": input_audit["context_hashes"][record["variant"]] == record["model_input_hashes"]["ordered_observed_context_global_indices"],
            "heldout_not_used_for_stopping": record["heldout_predictions_used_for_stopping"] is False,
            "full_early_stopping_protocol": all(protocol_checks.values()) and record["epoch_limit"] == 1000 and 50 <= record["epochs_completed"] <= 1000,
        }
        audits.append({"record": Path(os.path.relpath(record_path, REPOSITORY)).as_posix(),
                       "all_checks_passed": all(checks.values()), "checks": checks,
                       "recomputed_heldout_RMSE": rmse})
        if not all(checks.values()):
            raise AssertionError((record_path.name, checks))
    report = {
        "primary_runs": 12, "same_backend_same_seed_repeats": 1,
        "checks_per_run": len(audits[0]["checks"]),
        "all_checks_passed": all(item["all_checks_passed"] for item in audits),
        "input_audit_passed": input_audit["all_checks_passed"],
        "upstream_source_and_license_checks": upstream_checks,
        "recorded_runtime_protocol_checks": protocol_checks,
        "runs": audits,
    }
    write_json(args.results / "workflow_audit.json", report)
    print(json.dumps({key: report[key] for key in ("primary_runs", "same_backend_same_seed_repeats", "checks_per_run", "all_checks_passed")}, indent=2))


if __name__ == "__main__":
    main()
