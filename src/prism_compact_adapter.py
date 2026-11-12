"""Compact COVET and exhaustive AOT search using the pinned PRISM prior.

The caller supplies prior.py, for example with covet_compact.prism.load_prior.
Dense COVET, roots, and AOT features are omitted unless requested separately.
The returned model reconstructs roots and covariances for selected rows."""

from __future__ import annotations
import time
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.neighbors import kneighbors_graph
from covet_compact.core import (
    CompactCovet,
    compact_factors,
    global_statistics,
    pair_distances,
)
from covet_compact.prism import resolve_covet_batch_key


def compute_compact_covet(
    adata,
    prior,
    *,
    k_spatial=6,
    covet_gene_num=None,
    spatial_key="spatial",
    batch_key="batch",
    use_layer="log",
    use_obsm=None,
    missing_key="missing",
    observed_label=1,
    fallback_to_global_if_small_batch=True,
    copy_when_complete=False,
    dtype="float64",
    chunk_size=256,
):
    """Build factors using PRISM reference, gene, and spatial-neighbor selection.

    Prepared expression must be float64; this call applies no transform.
    All selected reference cells determine the global mean and shared
    ridge, with divisor k - 1. Factor storage dtype is explicit.
    At least three observed reference cells are required; k is capped at
    their count minus one, and batches need more than k cells to exclude self.

    Return (adata, reference, model, info). info holds original cell IDs;
    spatial_neighbors uses reference-local IDs. Missing cells do not
    enter reference statistics."""
    start = time.perf_counter()
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("Factor storage dtype must be float32 or float64")
    missing, observed = prior._get_missing_indices(adata, missing_key, observed_label)
    has_missing = len(missing) > 0
    if len(observed) < 3:
        raise ValueError("At least 3 non-missing reference cells required")
    if has_missing:
        ref = adata[observed, :].copy()
        ids = observed.copy()
    else:
        ref = adata.copy() if copy_when_complete else adata
        ids = np.arange(adata.n_obs, dtype=np.int64)
    ref.obs["original_index"] = ids.astype(np.int64)
    k = min(int(k_spatial), ref.n_obs - 1)
    if k < 2:
        raise ValueError("k must be at least 2 for the k-1 divisor")
    batch = resolve_covet_batch_key(
        prior, ref, batch_key, k, fallback_to_global_if_small_batch
    )
    X, genes = prior._select_covet_expression(
        ref,
        g=ref.n_vars if covet_gene_num is None else int(covet_gene_num),
        use_obsm=use_obsm,
        use_layer=use_layer,
        verbose=False,
    )
    # Use the same float64 expression on the dense and compact paths.
    X = np.asarray(X)
    if X.dtype != np.float64:
        raise TypeError(
            "Prepare the same float64 expression/layer for all paths; this adapter does not silently recast it"
        )
    selection = time.perf_counter() - start
    t = time.perf_counter()
    if batch == -1:
        graph = kneighbors_graph(
            ref.obsm[spatial_key], n_neighbors=k, mode="connectivity", n_jobs=-1
        ).tocoo()
        nn = np.asarray(graph.col).reshape(ref.n_obs, k)
    else:
        nn = prior.batch_knn(ref.obsm[spatial_key], ref.obs[batch], k)
    neighbor_seconds = time.perf_counter() - t
    t = time.perf_counter()
    mean, alpha = global_statistics(X, nn, chunk_size=chunk_size)
    statistics = time.perf_counter() - t
    t = time.perf_counter()
    B = np.empty((len(X), X.shape[1], min(k, X.shape[1])), dtype=dtype)
    for lo in range(0, len(X), chunk_size):
        A = (
            np.asarray(X[nn[lo : lo + chunk_size]], dtype=np.float64) - mean
        ) / np.sqrt(k - 1)
        B[lo : lo + len(A)] = compact_factors(A, alpha)
    model = CompactCovet(
        B,
        alpha,
        mean,
        {
            "k": k,
            "dtype": str(B.dtype),
            "n_cells": len(X),
            "n_genes": X.shape[1],
            "construction_dtype": "float64",
            "source": "pinned PRISM selection and spatial neighbors",
            "centering": "selected reference global",
            "divisor": k - 1,
        },
    )
    construction = time.perf_counter() - t
    ref.uns["CovGenes"] = genes
    ref.uns["COVET_genes"] = genes
    adata.uns.update(
        {
            "covet_mode": "auto_missing",
            "covet_missing_indices": missing,
            "covet_non_missing_indices": observed,
            "covet_ref_indices": ids,
            "covet_has_missing": has_missing,
            "covet_k_spatial": k,
            "covet_batch_key": batch,
            "covet_gene_num": len(genes),
            "CovGenes": genes,
            "COVET_genes": genes,
        }
    )
    info = {
        "mode": "auto_missing",
        "has_missing": has_missing,
        "missing_indices": missing,
        "non_missing_indices": observed,
        "ref_indices": ids,
        "n_obs_original": adata.n_obs,
        "n_obs_ref": ref.n_obs,
        "k_spatial": k,
        "batch_key": batch,
        "covet_gene_num": len(genes),
        "CovGenes": genes,
        "spatial_neighbors": nn,
        "timings": {
            "reference_gene_selection_seconds": selection,
            "spatial_neighbors_seconds": neighbor_seconds,
            "shared_statistics_seconds": statistics,
            "factor_construction_seconds": construction,
        },
        "optional_dense_outputs": "COVET/COVET_SQRT omitted; model.roots(ids)/covariances(ids) reconstruct only requested rows",
    }
    return adata, ref, model, info


def exhaustive_factor_neighbors(
    model, k_env, *, device="cpu", query_chunk=8, database_chunk=4096
):
    """Search every reference cell in chunks with Torch top-k.

    Return reference-local IDs and float32 squared distances. Search
    precision follows factor dtype; cancellation-prone pairs use
    float64 QR. Self is excluded. Equal distances can have different
    Torch ordering across devices or chunks."""
    B = model.factors
    n, g, k = B.shape
    ke = min(int(k_env), n - 1)
    if ke < 1:
        raise ValueError("k_env must be at least 1")
    dtype = torch.float64 if B.dtype == np.float64 else torch.float32
    bt = torch.as_tensor(B, dtype=dtype, device=device)
    norms = (bt.transpose(1, 2) @ bt).square().sum((1, 2))
    result = np.empty((n, ke), dtype=np.int64)
    values = np.empty((n, ke), dtype=np.float32)
    stable_pairs = 0
    max_cross_elements = 0
    with torch.no_grad():
        for start in range(0, n, query_chunk):
            end = min(n, start + query_chunk)
            q = bt[start:end]
            qflat = q.transpose(1, 2).reshape(-1, g)
            best_d = torch.empty((end - start, 0), dtype=dtype, device=device)
            best_i = torch.empty((end - start, 0), dtype=torch.long, device=device)
            for lo in range(0, n, database_chunk):
                hi = min(n, lo + database_chunk)
                z = bt[lo:hi]
                cross = (
                    (qflat @ z.permute(1, 0, 2).reshape(g, -1))
                    .reshape(end - start, k, hi - lo, k)
                    .permute(0, 2, 1, 3)
                )
                max_cross_elements = max(max_cross_elements, cross.numel())
                D = (
                    norms[start:end, None]
                    + norms[None, lo:hi]
                    - 2 * cross.square().sum((2, 3))
                )
                qids = torch.arange(start, end, device=device)
                local = qids - lo
                valid = (local >= 0) & (local < hi - lo)
                D[torch.arange(end - start, device=device)[valid], local[valid]] = (
                    float("inf")
                )
                flag = D <= 64 * torch.finfo(dtype).eps * torch.maximum(
                    norms[start:end, None] + norms[None, lo:hi],
                    torch.ones((), dtype=dtype, device=device),
                )
                if flag.any():
                    ij = torch.nonzero(flag).cpu().numpy()
                    pairs = np.column_stack([ij[:, 0] + start, ij[:, 1] + lo])
                    stable = pair_distances(B, pairs, accumulation="float64")
                    D[
                        torch.as_tensor(ij[:, 0], device=device),
                        torch.as_tensor(ij[:, 1], device=device),
                    ] = torch.as_tensor(stable, device=device, dtype=dtype)
                    stable_pairs += len(pairs)
                take = min(ke, hi - lo)
                d, ii = torch.topk(D, take, dim=1, largest=False, sorted=True)
                ii += lo
                if best_d.shape[1]:
                    cd = torch.cat([best_d, d], 1)
                    ci = torch.cat([best_i, ii], 1)
                    best_d, order = torch.topk(
                        cd, min(ke, cd.shape[1]), dim=1, largest=False, sorted=True
                    )
                    best_i = torch.gather(ci, 1, order)
                else:
                    best_d, best_i = d, ii
                del cross, D
            result[start:end] = best_i.cpu().numpy()
            values[start:end] = (
                torch.clamp(best_d, min=0).cpu().numpy().astype(np.float32)
            )
    return (
        result,
        values,
        {
            "stable_pair_evaluations": stable_pairs,
            "largest_cross_product_elements": max_cross_elements,
            "factor_device_bytes": bt.numel() * bt.element_size(),
            "search_dtype": str(dtype),
            "query_chunk": query_chunk,
            "database_chunk": database_chunk,
            "search": "exhaustive, no sketches or ANN",
        },
    )


def compute_compact_aot(
    adata,
    ref,
    model,
    prior,
    *,
    k_env=30,
    device="cpu",
    aot_ref_key="aot_distances_ref",
    aot_key="aot_distances",
    symmetrize=False,
    symmetrize_method="max",
    store_neighbor_index=True,
    query_chunk=8,
    database_chunk=4096,
):
    """Store the directed reference graph and remap it to original cell IDs.

    Sparse edges store float32 squared root distances. Symmetrization is
    optional. Explicit neighbor matrices use original IDs; ties retain
    the released PRISM sorting behavior."""
    n = ref.n_obs
    ke = n - 1 if k_env is None else min(int(k_env), n - 1)
    start = time.perf_counter()
    idx, dist, diagnostic = exhaustive_factor_neighbors(
        model, ke, device=device, query_chunk=query_chunk, database_chunk=database_chunk
    )
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    search = time.perf_counter() - start
    t = time.perf_counter()
    D = sp.csr_matrix(
        (dist.ravel(), (np.repeat(np.arange(n), ke), idx.ravel())), shape=(n, n)
    )
    if symmetrize:
        if symmetrize_method == "max":
            D = D.maximum(D.T)
        elif symmetrize_method == "average":
            D = 0.5 * (D + D.T)
        else:
            raise ValueError("symmetrize_method must be max or average")
    ref.obsp[aot_ref_key] = D
    ids = np.asarray(ref.obs["original_index"], dtype=np.int64)
    adata.obsp[aot_key] = prior._remap_subset_graph_to_original(D, ids, adata.n_obs)
    adata.uns.update(
        {
            "aot_mode": "auto_missing",
            "aot_ref_indices": ids,
            "aot_k_env": ke,
            "aot_key": aot_key,
            "aot_ref_key": aot_ref_key,
            "aot_feature_key": None,
        }
    )
    neighbors = distances = None
    if store_neighbor_index:
        neighbors, distances = prior._save_aot_neighbor_index_matrix(
            adata, aot_key, ids
        )
    info = {
        "mode": "auto_missing",
        "ref_indices": ids,
        "n_obs_original": adata.n_obs,
        "n_obs_ref": n,
        "k_env": ke,
        "aot_key": aot_key,
        "aot_ref_key": aot_ref_key,
        "aot_feature_key": None,
        "neighbor_indices_key": (
            "aot_neighbor_indices" if store_neighbor_index else None
        ),
        "neighbor_distances_key": (
            "aot_neighbor_distances" if store_neighbor_index else None
        ),
        "neighbor_indices": neighbors,
        "neighbor_distances": distances,
        "timings": {
            "exhaustive_search_seconds": search,
            "graph_remap_metadata_seconds": time.perf_counter() - t,
        },
        "diagnostics": diagnostic,
    }
    return adata, ref, info


def dense_validation_aot(adata, ref, model, prior, **kwargs):
    """Reconstruct every float32 root for small dense validation controls."""
    ref.obsm["COVET_SQRT"] = model.roots(np.arange(ref.n_obs)).astype(np.float32)
    return prior.compute_aot(adata, ref, **kwargs)
