"""Optional equality rule shared by dense and compact paths.

Identical multisets of centered outer-product terms certify equal
covariances under one k, mean, and ridge. This certificate is sufficient
but does not identify every algebraically equal covariance. It uses no
distance threshold or approximation. The wrapper sets only certified
stored weights to zero; released PRISM still drops zero sparse edges."""

import numpy as np
from sklearn.neighbors import kneighbors_graph

POLICY = "certified_identical_centered_outer_terms_v1"


def certified_groups(X, neighbors, mean):
    """Label equal centered outer-product multisets in reference-local order.

    Expression and mean must be float64. Row signs and order are
    canonicalized; signatures compare full bytes, not hash values."""
    X = np.asarray(X)
    mean = np.asarray(mean)
    if X.dtype != np.float64 or mean.dtype != np.float64:
        raise TypeError(
            "Certificate requires the configured float64 expression/statistics"
        )
    labels = np.empty(len(X), dtype=np.int64)
    seen = {}
    for i, nn in enumerate(neighbors):
        rows = np.array(X[nn] - mean, dtype=np.float64, copy=True)
        if not np.isfinite(rows).all():
            raise ValueError("Finite expression required")
        first = rows[np.arange(len(rows)), np.argmax(rows != 0, axis=1)]
        rows[first < 0] *= -1
        rows[rows == 0] = 0.0  # Signed zero has the same outer product.
        # Compare full row bytes so hash collisions cannot create a match.
        signature = b"".join(sorted(row.tobytes() for row in rows))
        if signature not in seen:
            seen[signature] = len(seen)
        labels[i] = seen[signature]
    return labels


def certificate_from_reference(
    ref, prior, covet_info, *, spatial_key="spatial", use_layer="log"
):
    """Build equality labels from the construction expression layer.

    Pass the same use_layer as construction. For use_obsm references, call
    certified_groups with the construction expression, neighbors, and mean.
    """
    X, _ = prior._select_covet_expression(
        ref, g=covet_info["covet_gene_num"], use_layer=use_layer, verbose=False
    )
    k = covet_info["k_spatial"]
    batch = covet_info["batch_key"]
    if batch == -1:
        nn = (
            kneighbors_graph(
                ref.obsm[spatial_key], n_neighbors=k, mode="connectivity", n_jobs=-1
            )
            .tocoo()
            .col.reshape(ref.n_obs, k)
        )
    else:
        nn = prior.batch_knn(ref.obsm[spatial_key], ref.obs[batch], k)
    return certified_groups(X, nn, X.mean(axis=0))


def apply_certified_zero_contract(
    adata,
    ref,
    prior,
    groups,
    *,
    aot_ref_key="aot_distances_ref",
    aot_key="aot_distances",
    store_neighbor_index=True
):
    """Set certified stored edges to zero before symmetrization or consumption.

    Keep explicit zeros and the existing candidate set. The released
    consumer still removes zero edges; no replacement neighbors are added."""
    D = ref.obsp[aot_ref_key].tocsr(copy=True)
    groups = np.asarray(groups)
    if len(groups) != ref.n_obs:
        raise ValueError("Reference-local certificate IDs required")
    rows = np.repeat(np.arange(ref.n_obs), np.diff(D.indptr))
    mask = groups[rows] == groups[D.indices]
    changed = int(np.count_nonzero(D.data[mask] != 0))
    D.data[mask] = 0.0
    # Preserve stored edges; the released consumer will remove zero weights.
    ref.obsp[aot_ref_key] = D
    ref.uns["covet_zero_equivalence_groups"] = groups
    ids = np.asarray(ref.obs["original_index"], dtype=np.int64)
    adata.obsp[aot_key] = prior._remap_subset_graph_to_original(D, ids, adata.n_obs)
    adata.uns["aot_zero_policy"] = POLICY
    ni = nd = None
    if store_neighbor_index:
        ni, nd = prior._save_aot_neighbor_index_matrix(adata, aot_key, ids)
    return {
        "zero_policy": POLICY,
        "certified_stored_pairs": int(mask.sum()),
        "positive_weights_changed_to_exact_zero": changed,
        "reference_equivalence_classes": int(len(np.unique(groups))),
        "neighbor_indices": ni,
        "neighbor_distances": nd,
    }


def certified_pair_distances(model, pairs, groups, **kwargs):
    """Set certified equal reference-local pairs to exact zero."""
    pairs = np.asarray(pairs, dtype=np.int64)
    d = model.distances(pairs, **kwargs)
    groups = np.asarray(groups)
    d[groups[pairs[:, 0]] == groups[pairs[:, 1]]] = 0.0
    return d
