"""Run a small synthetic reference through the packaged PRISM adapter."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
import torch

import covet_compact
from covet_compact.prism import load_prior
import prism_compact_adapter as adapter
from prism_compact_io import save_reference, StoredReference
from prism_zero_contract import (
    POLICY,
    apply_certified_zero_contract,
    certified_groups,
    certified_pair_distances,
)


def synthetic_input():
    """Return 48 cells and 12 genes; coordinates use arbitrary synthetic units."""
    rng = np.random.default_rng(20261005)
    counts = rng.poisson(3.0, size=(48, 12)).astype(np.float64)
    expression = np.log1p(counts)
    obs = pd.DataFrame(
        {
            "batch": ["synthetic"] * len(counts),
            "missing": np.ones(len(counts), dtype=np.int64),
            "source_row": 1000 + 3 * np.arange(len(counts)),
        },
        index=[f"cell_{i:03d}" for i in range(len(counts))],
    )
    var = pd.DataFrame(index=[f"gene_{i:02d}" for i in range(counts.shape[1])])
    data = ad.AnnData(X=counts, obs=obs, var=var)
    data.layers["log"] = expression
    data.obsm["spatial"] = rng.normal(size=(len(counts), 2))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--zero-policy",
        action="store_true",
        help="Apply the optional certified equality rule before consumption.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available; use --device cpu.")

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prior = load_prior()
    data = synthetic_input()
    data, ref, model, covet_info = adapter.compute_compact_covet(
        data,
        prior,
        k_spatial=6,
        covet_gene_num=data.n_vars,
        dtype="float64",
        chunk_size=16,
    )
    data, ref, aot_info = adapter.compute_compact_aot(
        data,
        ref,
        model,
        prior,
        k_env=12,
        device=args.device,
        query_chunk=8,
        database_chunk=24,
        symmetrize=False,
    )
    groups = None
    zero_info = None
    if args.zero_policy:
        groups = certified_groups(
            np.asarray(ref.layers["log"]),
            covet_info["spatial_neighbors"],
            model.mean,
        )
        zero_info = apply_certified_zero_contract(data, ref, prior, groups)

    # Target-observed IDs index the original input, not the selected reference.
    observed_ids = np.flatnonzero(np.arange(data.n_obs) % 6 != 0)
    target_local, target_ids = prior.prepare_similarity_subset(
        data.obsp["aot_distances"],
        observed_ids,
        k_top=3,
        device="cpu",
        verbose=False,
    )
    target_local = target_local.cpu().numpy()
    target_ids = target_ids.cpu().numpy()
    selected_original = target_ids[target_local]
    if selected_original.shape != (data.n_obs, 3):
        raise AssertionError("Unexpected consumer output shape")
    if np.any(selected_original == np.arange(data.n_obs)[:, None]):
        raise AssertionError("Consumer returned a self neighbor")

    args.output.mkdir(parents=True, exist_ok=False)
    save_npz(args.output / "aot_graph.npz", data.obsp["aot_distances"])
    np.savez(
        args.output / "consumer.npz",
        observed_original_ids=target_ids,
        target_local_neighbors=target_local,
        original_neighbors=selected_original,
        reference_original_ids=covet_info["ref_indices"],
        reference_cell_names=np.asarray(ref.obs_names, dtype=str),
        source_rows=np.asarray(ref.obs["source_row"], dtype=np.int64),
    )
    save_reference(args.output / "reference", model, ref, covet_info, groups)
    stored = StoredReference(args.output / "reference")
    original_ids = np.asarray(covet_info["ref_indices"])
    root_ids = np.array([0, 7, 47])
    pairs = np.array([[0, 1], [0, 0], [3, 47]], dtype=np.int64)
    expected_distances = (
        model.distances(pairs)
        if groups is None
        else certified_pair_distances(model, pairs, groups)
    )
    np.testing.assert_array_equal(
        stored.roots(original_ids[root_ids]), model.roots(root_ids)
    )
    np.testing.assert_array_equal(
        stored.distances(original_ids[pairs]), expected_distances
    )
    summary = {
        "input": "deterministic synthetic counts; log1p float64 layer",
        "seed": 20261005,
        "n_cells": data.n_obs,
        "n_genes": data.n_vars,
        "spatial_coordinate_units": "arbitrary synthetic units",
        "factor_shape": list(model.factors.shape),
        "factor_dtype": str(model.factors.dtype),
        "search_device": args.device,
        "search_dtype": aot_info["diagnostics"]["search_dtype"],
        "graph_dtype": str(data.obsp["aot_distances"].dtype),
        "alpha": model.alpha,
        "consumer_shape": list(selected_original.shape),
        "zero_policy": POLICY if groups is not None else None,
        "zero_weights_changed": (
            zero_info["positive_weights_changed_to_exact_zero"]
            if zero_info is not None
            else 0
        ),
        "sidecar_roundtrip": "roots and pair distances exactly equal",
        "import_paths": {
            "covet_compact": str(Path(covet_compact.__file__).resolve()),
            "adapter": str(Path(adapter.__file__).resolve()),
            "prior": str(Path(prior.__file__).resolve()),
        },
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    print(
        f"Saved {data.n_obs} cells, {data.n_vars} genes, "
        f"{selected_original.shape[1]} consumer neighbors per cell to {args.output}"
    )
    print("Sidecar roots and pair distances matched after reload.")


if __name__ == "__main__":
    main()
