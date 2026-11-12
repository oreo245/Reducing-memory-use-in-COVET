"""Optional independent float64 rescans of selected sparse-graph rows.

This CPU reference path reconstructs principal roots from original prepared
expression with SciPy's thin SVD. It does not rerank stored float32 factors,
round distances, or change the default graph builders. Only requested rows
are replaced. A scan remains exhaustive and can be expensive.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from prism_zero_contract import certified_groups


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _principal_root(expression, neighbors, mean, alpha, representative):
    """Independent thin-SVD root, including the shared identity term."""
    centered = (expression[neighbors[representative]] - mean) / np.sqrt(neighbors.shape[1] - 1)
    if not np.isfinite(centered).all():
        raise ValueError("Centered expression overflowed float64")
    _, singular, vh = scipy.linalg.svd(
        centered, full_matrices=False, check_finite=False, lapack_driver="gesvd"
    )
    ridge = np.sqrt(alpha)
    denominator = np.hypot(singular, ridge) + ridge
    # Rationalized sqrt(s**2 + alpha) - sqrt(alpha), without squaring s.
    weight = singular * np.divide(singular, denominator,
                                  out=np.zeros_like(singular), where=denominator > 0)
    root = (vh.T * weight) @ vh
    root[np.diag_indices_from(root)] += ridge
    if not np.isfinite(root).all():
        raise ValueError("Principal root overflowed float64")
    return root


def refine_neighbor_rows(expression, neighbors, mean, alpha, graph, query_ids, *,
                         database_chunk=64, max_distance_bytes=256 * 2**20):
    """Independently rescan all candidates for specified reference-local rows.

    ``expression`` and ``mean`` must be the original prepared float64 input
    and its shared construction mean. ``neighbors`` fixes its self-excluded
    spatial neighborhoods; ``alpha`` is the shared nonnegative ridge. The
    caller must supply the same reference and statistics used for ``graph``.
    Each requested row retains its original stored degree. Squared Frobenius
    root distances are ordered by raw float64 value, then reference-local ID.
    No tolerance buckets or replacement of dropped zero edges is used.

    Exact outer-product certificates select the lowest-ID representative of
    each proven equal-covariance class. Its independently reconstructed root
    is used for every class member, including positive equal-distance ties.
    Certified same-class stored weights are zero; the released sparse PRISM
    consumer still discards them, without refilling the row.

    Return ``(new_csr, info)``. Output weights are float64 so refinement is not
    lost in float32 serialization; untouched rows retain their exact original
    entry order, IDs and numeric values. This is a finite-precision reference
    for the requested rows, not proof of exact real-arithmetic or legacy tie
    ordering, and says nothing about unrequested rows.

    ``max_distance_bytes`` bounds the planned Q-by-N score buffer, Q full
    query roots, streamed database roots/differences, sorting arrays and SVD
    construction arrays. It excludes existing input/output graphs/expression,
    certificate signatures and library workspaces; it is not a process-memory
    guarantee. The bound is checked before certificates or any SVD is run.
    No N-by-G-by-G root array or N-by-N distance array is constructed unless
    the caller explicitly requests all N rows within this budget.
    """
    started = time.perf_counter()
    database_chunk = _positive_integer(database_chunk, "database_chunk")
    max_distance_bytes = _positive_integer(max_distance_bytes, "max_distance_bytes")
    expression, mean, neighbors = np.asarray(expression), np.asarray(mean), np.asarray(neighbors)
    if expression.dtype != np.float64 or mean.dtype != np.float64:
        raise TypeError("Original expression and mean must be float64")
    if expression.ndim != 2 or expression.shape[0] < 3 or expression.shape[1] < 1:
        raise ValueError("expression must have shape (N,G), with N>=3 and G>=1")
    n, g = expression.shape
    if mean.shape != (g,) or not np.isfinite(expression).all() or not np.isfinite(mean).all():
        raise ValueError("Finite expression and a finite mean of shape (G,) are required")
    if (neighbors.ndim != 2 or neighbors.shape[0] != n or not 2 <= neighbors.shape[1] < n
            or not np.issubdtype(neighbors.dtype, np.integer)):
        raise ValueError("neighbors must be an integer (N,k) array with 2<=k<N")
    if np.any(neighbors < 0) or np.any(neighbors >= n):
        raise ValueError("Spatial neighbor index out of bounds")
    if np.any(neighbors == np.arange(n)[:, None]):
        raise ValueError("Spatial neighborhoods must exclude self")
    if np.any(np.diff(np.sort(neighbors, axis=1), axis=1) == 0):
        raise ValueError("Spatial neighborhoods must not contain duplicate IDs")
    if (np.ndim(alpha) != 0 or isinstance(alpha, (bool, np.bool_))
            or not np.isrealobj(alpha) or not np.isfinite(alpha) or alpha < 0):
        raise ValueError("alpha must be a finite nonnegative scalar")
    alpha = float(alpha)
    if not sp.issparse(graph) or graph.format != "csr" or graph.shape != (n, n):
        raise ValueError("graph must be a CSR sparse matrix of shape (N,N)")
    if graph.data.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("Graph weights must be float32 or float64 to preserve untouched values")
    graph.copy().check_format(full_check=True)
    if not np.isrealobj(graph.data) or not np.isfinite(graph.data).all() or np.any(graph.data < 0):
        raise ValueError("Graph weights must be finite, real and nonnegative")
    query_ids = np.asarray(query_ids)
    if query_ids.ndim != 1 or (query_ids.size and not np.issubdtype(query_ids.dtype, np.integer)):
        raise ValueError("query_ids must be a one-dimensional integer array")
    query_ids = query_ids.astype(np.int64)
    if query_ids.size and (query_ids.min() < 0 or query_ids.max() >= n):
        raise ValueError("Query index out of bounds")
    if len(np.unique(query_ids)) != len(query_ids):
        raise ValueError("query_ids must be unique")
    degrees = np.diff(graph.indptr)[query_ids]
    if np.any(degrees > n - 1):
        raise ValueError("A refined row cannot retain more than N-1 self-excluded candidates")
    for row in query_ids:
        ids = graph.indices[graph.indptr[row]:graph.indptr[row + 1]]
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Refined graph rows must not contain duplicate candidate IDs")
    q, d, k = len(query_ids), min(database_chunk, n), neighbors.shape[1]
    memory = {
        "distance_buffer_bytes": q * n * 8,
        "query_root_bytes": q * g * g * 8,
        "streamed_root_and_difference_bytes": 3 * d * g * g * 8,
        "ranking_workspace_bytes": 4 * n * 8,
        "root_construction_array_bytes": (4 * k * g + 2 * g * g + 4 * k * k) * 8,
    }
    planned = sum(memory.values()) if q else 0
    if planned > max_distance_bytes:
        raise MemoryError(f"Planned refinement arrays need {planned} bytes; max_distance_bytes={max_distance_bytes}")
    # scipy.sparse.astype may canonicalize an unsorted CSR as a side effect.
    # Copy the three arrays explicitly to preserve untouched entry order.
    result = sp.csr_matrix((graph.data.astype(np.float64, copy=True),
                            graph.indices.copy(), graph.indptr.copy()),
                           shape=graph.shape, copy=False)
    info = {
        "policy": "independent_scipy_gesvd_float64_full_scan_certified_classes_v1",
        "query_ids": query_ids.tolist(), "rows_refined": q,
        "candidate_pairs_scanned": q * (n - 1), "reference_cells": n,
        "retained_degrees": degrees.astype(int).tolist(),
        "distance_dtype": "float64", "output_graph_dtype": "float64",
        "tie_order": "raw float64 squared root distance, then reference-local cell ID",
        "root_solver": "scipy.linalg.svd, thin SVD, lapack_driver=gesvd, original float64 expression",
        "database_chunk": database_chunk, "planned_array_bytes": planned,
        "array_memory_components": memory, "max_distance_bytes": max_distance_bytes,
        "memory_qualification": "planned arrays only; excludes existing inputs/output graph, certificate signatures and library workspaces",
        "zero_policy": "certified same-class roots coincide; set retained same-class weights to zero; no refill after consumer drops zeros",
        "scope": "Only requested rows independently rescanned; finite-precision CPU reference, not universal real-arithmetic exactness or legacy tie-order agreement",
    }
    if not q:
        info.update({"root_evaluations": 0, "certified_stored_pairs": 0,
                     "timings": {"total_seconds": time.perf_counter() - started}})
        return result, info
    t = time.perf_counter()
    groups = certified_groups(expression, neighbors, mean)
    _, first = np.unique(groups, return_index=True)
    representative = first[groups]
    certificate_seconds = time.perf_counter() - t
    query_roots = np.empty((q, g, g), dtype=np.float64)
    root_evaluations, root_seconds = 0, 0.0
    # Query roots are also the only persistent root cache.
    query_cache = {}
    t = time.perf_counter()
    for i, row in enumerate(query_ids):
        rep = int(representative[row])
        if rep not in query_cache:
            query_cache[rep] = i
            query_roots[i] = _principal_root(expression, neighbors, mean, alpha, rep)
            root_evaluations += 1
        else:
            query_roots[i] = query_roots[query_cache[rep]]
    root_seconds += time.perf_counter() - t
    distances = np.empty((q, n), dtype=np.float64)
    distance_seconds = 0.0
    for lo in range(0, n, database_chunk):
        hi = min(n, lo + database_chunk)
        t = time.perf_counter()
        reps, inverse = np.unique(representative[lo:hi], return_inverse=True)
        roots = np.empty((len(reps), g, g), dtype=np.float64)
        for j, rep in enumerate(reps):
            if int(rep) in query_cache:
                roots[j] = query_roots[query_cache[int(rep)]]
            else:
                roots[j] = _principal_root(expression, neighbors, mean, alpha, int(rep))
                root_evaluations += 1
        database_roots = roots[inverse]
        root_seconds += time.perf_counter() - t
        t = time.perf_counter()
        for i in range(q):
            delta = database_roots - query_roots[i]
            np.square(delta, out=delta)
            distances[i, lo:hi] = delta.sum(axis=(1, 2), dtype=np.float64)
            del delta
        distance_seconds += time.perf_counter() - t
        del roots, database_roots
    if not np.isfinite(distances).all():
        raise ValueError("Squared root distances overflowed float64")
    t = time.perf_counter()
    all_ids = np.arange(n, dtype=np.int64)
    certified_stored_pairs = 0
    for i, row in enumerate(query_ids):
        distances[i, row] = np.inf
        ids = np.lexsort((all_ids, distances[i]))[:degrees[i]]
        vals = distances[i, ids].copy()
        zero = groups[ids] == groups[row]
        vals[zero] = 0.0
        certified_stored_pairs += int(zero.sum())
        begin, end = result.indptr[row:row + 2]
        result.indices[begin:end] = ids
        result.data[begin:end] = vals
    # Modified rows are ordered by distance/ID, not necessarily column ID.
    result.has_sorted_indices = False
    result.has_canonical_format = False
    ranking_seconds = time.perf_counter() - t
    info.update({
        "reference_equivalence_classes": len(first),
        "class_representative": "lowest reference-local cell ID",
        "root_evaluations": root_evaluations,
        "certified_stored_pairs": certified_stored_pairs,
        "timings": {"certificate_seconds": certificate_seconds,
                    "root_construction_seconds": root_seconds,
                    "distance_seconds": distance_seconds, "ranking_seconds": ranking_seconds,
                    "total_seconds": time.perf_counter() - started},
    })
    return result, info
