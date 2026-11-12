"""Memory-guarded, measured selection of compact or packed dense COVET.

The dense backend is an independent chunked covariance/eigh implementation,
not a reconstruction from compact factors or the unmodified PRISM allocator.
Both backends use the same selected reference, spatial neighbors, global
statistics, representation precision, exhaustive Torch search and released
PRISM graph consumer. Pilot predictions are local estimates, not guarantees.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.neighbors import kneighbors_graph

from .core import CompactCovet, compact_factors, global_statistics, pair_distances
from .prism import resolve_covet_batch_key
from prism_zero_contract import POLICY, apply_certified_zero_contract, certified_groups


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _validate_dtype(dtype):
    result = np.dtype(dtype)
    if result not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("dtype must be float32 or float64")
    return result


def estimate_memory(n, g, k, *, k_env=30, dtype="float64", device="cpu",
                    chunk_size=256, query_chunk=8, database_chunk=4096):
    """Conservative additional-allocation estimates in bytes, by backend.

    Includes expression extraction, neighborhoods, certificate signatures,
    representation, graph copies and chunk workspaces. Existing AnnData and
    unrelated process/library allocations are outside this model. Allocator
    workspace estimates are guards, not measured peak-memory guarantees.
    """
    if n < 2 or g < 1 or k < 2 or k >= n:
        raise ValueError("Require n>=3, g>=1 and 2<=k<n")
    if min(chunk_size, query_chunk, database_chunk) < 1 or (k_env is not None and k_env < 1):
        raise ValueError("Chunk sizes and k_env must be positive")
    s = _validate_dtype(dtype).itemsize
    r, c, q, d = min(k, g), min(n, chunk_size), min(n, query_chunk), min(n, database_chunk)
    ke = n - 1 if k_env is None else min(k_env, n - 1)
    # Full float64 selection and signatures remain on host. Account for both
    # Python dictionary signatures and their expression-construction chunks.
    common = n * g * 8 + n * k * 8 + 2 * n * k * g * 8
    common += n * 128 + 4 * n * ke * (8 + 4) + 4 * (n + 1) * 8
    result = {}
    for backend in ("compact", "dense"):
        width = g * r if backend == "compact" else g * (g + 1) // 2
        representation = n * width * s
        construction = (8 * c * (g * r + r * r + k * g) * 8
                        if backend == "compact" else 10 * c * g * g * 8 + c * k * g * 8)
        # Compact cross and square/reduction temporaries; dense matrix product
        # and norms. z.permute(...).reshape(...) may copy the database chunk.
        search = (3 * q * d * r * r * s + d * g * r * s
                  if backend == "compact" else 4 * q * d * s)
        search += 4 * q * (d + ke) * (8 + s) + n * 8
        if backend == "dense":
            search += min(n, 128) * width * s
        cuda = torch.device(device).type == "cuda"
        host = common + representation + (max(construction, search) if not cuda else c * width * s)
        accelerator = representation + max(construction, search) if cuda else 0
        result[backend] = {
            "host_bytes": int(host), "device_bytes": int(accelerator),
            "representation_bytes": int(representation),
            "construction_workspace_bytes": int(construction),
            "search_workspace_bytes": int(search),
        }
    return result


def choose_backend(estimates, *, memory_budget_bytes, host_memory_budget_bytes,
                   projected_seconds=None, mode="auto"):
    """Choose a feasible backend using measured projected runtime.

    A fixed mode still obeys both memory guards. Multiple feasible automatic
    candidates require measured costs; callers cannot accidentally turn this
    into an undocumented dimension-only heuristic.
    """
    if mode not in ("auto", "compact", "dense"):
        raise ValueError("mode must be auto, compact or dense")
    if memory_budget_bytes < 0 or host_memory_budget_bytes < 1:
        raise ValueError("Memory budgets must be nonnegative (host positive)")
    feasible = {name: (int(item["host_bytes"]) <= host_memory_budget_bytes
                       and int(item["device_bytes"]) <= memory_budget_bytes)
                for name, item in estimates.items()}
    candidates = [name for name in ("compact", "dense") if feasible[name]]
    if mode != "auto":
        if not feasible[mode]:
            raise MemoryError(f"Requested {mode} backend exceeds estimated host/device memory budget")
        selected, reason = mode, "explicit backend; estimated host/device memory fits"
    elif not candidates:
        raise MemoryError("Neither backend fits estimated host/device memory budgets; reduce reference/genes, dtype or chunk sizes")
    elif len(candidates) == 1:
        selected, reason = candidates[0], "only backend fitting estimated host/device memory budgets"
    else:
        if projected_seconds is None or any(name not in projected_seconds for name in candidates):
            raise ValueError("Automatic selection with two feasible backends requires pilot projected_seconds")
        costs = {name: float(projected_seconds[name]) for name in candidates}
        if any(not np.isfinite(value) or value < 0 for value in costs.values()):
            raise ValueError("Pilot projected_seconds must be finite and nonnegative")
        selected = min(candidates, key=lambda name: (costs[name], estimates[name]["host_bytes"], name))
        reason = "lowest measured-pilot projected construction plus exhaustive-search time among memory-feasible backends"
    return {"requested_mode": mode, "selected_backend": selected, "reason": reason,
            "feasible": feasible, "estimates": estimates,
            "memory_budget_bytes": int(memory_budget_bytes),
            "host_memory_budget_bytes": int(host_memory_budget_bytes),
            "projected_seconds": projected_seconds or {}}


@dataclass
class DenseCovet:
    """Weighted-upper root features, built independently from covariances."""

    features: np.ndarray
    alpha: float
    mean: np.ndarray
    metadata: dict

    def roots(self, indices):
        g = len(self.mean)
        tri = np.triu_indices(g)
        selected = np.asarray(self.features[indices])
        values = selected.copy()
        values[..., tri[0] != tri[1]] /= np.sqrt(2.)
        roots = np.zeros((*values.shape[:-1], g, g), dtype=values.dtype)
        roots[..., tri[0], tri[1]] = values
        roots[..., tri[1], tri[0]] = values
        return roots

    def covariances(self, indices):
        roots = self.roots(indices)
        return roots @ roots.swapaxes(-1, -2)

    def distances(self, pairs, *, chunk_size=512, **kwargs):
        if kwargs:
            raise TypeError(f"Unsupported dense distance arguments: {sorted(kwargs)}")
        pairs = np.asarray(pairs, dtype=np.int64)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("pairs must have shape (P,2)")
        if pairs.size and (pairs.min() < 0 or pairs.max() >= len(self.features)):
            raise ValueError("Pair index out of bounds")
        result = np.empty(len(pairs), dtype=np.float64)
        for lo in range(0, len(pairs), chunk_size):
            ids = pairs[lo:lo + chunk_size]
            delta = self.features[ids[:, 0]].astype(np.float64) - self.features[ids[:, 1]].astype(np.float64)
            result[lo:lo + len(ids)] = np.sum(delta * delta, axis=1)
        return result


def _construct(X, nn, mean, alpha, backend, dtype, device, chunk_size, ids=None):
    ids = np.arange(len(X)) if ids is None else np.asarray(ids, dtype=np.int64)
    g, k = X.shape[1], nn.shape[1]
    shape = ((len(ids), g, min(k, g)) if backend == "compact"
             else (len(ids), g * (g + 1) // 2))
    output = np.empty(shape, dtype=dtype)
    is_cuda = torch.device(device).type == "cuda"
    if backend == "dense":
        tri = np.triu_indices(g)
        offdiag = tri[0] != tri[1]
        if is_cuda:
            t0, t1 = [torch.as_tensor(item, device=device) for item in tri]
            toff = torch.as_tensor(offdiag, device=device)
    for lo in range(0, len(ids), chunk_size):
        block = ids[lo:lo + chunk_size]
        A = (np.asarray(X[nn[block]], dtype=np.float64) - mean) / np.sqrt(k - 1)
        if is_cuda:
            a = torch.as_tensor(A, device=device, dtype=torch.float64)
            if backend == "compact":
                from .cuda import compact_factors as cuda_factors
                result = cuda_factors(a, alpha)
            else:
                covariance = a.transpose(-1, -2) @ a
                covariance.diagonal(dim1=-2, dim2=-1).add_(alpha)
                values, vectors = torch.linalg.eigh(covariance)
                root = (vectors * values.clamp_min(0).sqrt()[:, None, :]) @ vectors.transpose(-1, -2)
                result = root[:, t0, t1]
                result[:, toff] *= math.sqrt(2.)
            output[lo:lo + len(block)] = result.cpu().numpy()
            del a, result
            if backend == "dense":
                del covariance, values, vectors, root
        elif backend == "compact":
            output[lo:lo + len(block)] = compact_factors(A, alpha)
        else:
            covariance = A.swapaxes(-1, -2) @ A
            covariance[:, np.arange(g), np.arange(g)] += alpha
            values, vectors = np.linalg.eigh(covariance)
            root = (vectors * np.sqrt(np.maximum(values, 0))[:, None, :]) @ vectors.swapaxes(-1, -2)
            packed = root[:, tri[0], tri[1]]
            packed[:, offdiag] *= np.sqrt(2.)
            output[lo:lo + len(block)] = packed
    metadata = {"backend": backend, "dtype": str(np.dtype(dtype)),
                "construction_dtype": "float64", "construction_device": str(device),
                "n_cells": len(ids), "n_genes": g, "k": k,
                "centering": "selected reference global", "divisor": k - 1}
    return (CompactCovet(output, alpha, mean, metadata) if backend == "compact"
            else DenseCovet(output, alpha, mean, metadata))


def _representation(model, device):
    data = model.factors if isinstance(model, CompactCovet) else model.features
    tensor = torch.as_tensor(data, device=device)
    if tensor.ndim == 3:
        norms = (tensor.transpose(-1, -2) @ tensor).square().sum((-1, -2))
    else:
        # Packed full-Xenium features can nearly fill a GPU. Squaring the
        # entire representation would temporarily double its allocation.
        norms = tensor.new_empty(len(tensor))
        for lo in range(0, len(tensor), 128):
            norms[lo:lo + 128] = tensor[lo:lo + 128].square().sum(1)
    return tensor, norms


def _distance_block(tensor, norms, start, end, lo, hi, *, compact):
    q, d = tensor[start:end], tensor[lo:hi]
    if compact:
        k, g = tensor.shape[-1], tensor.shape[-2]
        cross = (q.transpose(1, 2).reshape(-1, g) @ d.permute(1, 0, 2).reshape(g, -1))
        cross = cross.reshape(end - start, k, hi - lo, k)
        product = cross.square().sum((1, 3))
    else:
        product = q @ d.T
    return norms[start:end, None] + norms[None, lo:hi] - 2 * product


def _pilot(X, nn, mean, alpha, candidates, *, dtype, device, chunk_size,
           query_chunk, database_chunk, pilot_cells, pilot_repeats, k_env):
    n = len(X)
    count = min(n, pilot_cells)
    ids = np.unique(np.linspace(0, n - 1, count, dtype=np.int64))
    p = len(ids)
    records = {}
    costs = {}
    for backend in candidates:
        construction_times, search_times, transfer_times, expansion_times = [], [], [], []
        row_width = X.shape[1] * min(nn.shape[1], X.shape[1]) if backend == "compact" else X.shape[1] * (X.shape[1] + 1) // 2
        # Timing-only repeated samples exercise a realistic rectangular GEMM
        # without constructing thousands of pilot dense eigensolves. The
        # repeat buffer is bounded at 128 MiB (or one query block if larger).
        database_cells = min(n, database_chunk, max(query_chunk, 128 * 2**20 // (row_width * np.dtype(dtype).itemsize)))
        q = min(query_chunk, p, database_cells)
        ke = n - 1 if k_env is None else min(int(k_env), n - 1)
        # First repetition warms library kernels. Its overhead remains in
        # total selector timing; it is not subtracted from execution cost.
        for repeat in range(pilot_repeats + 1):
            _sync(device)
            start = time.perf_counter()
            model = _construct(X, nn, mean, alpha, backend, dtype, device, chunk_size, ids)
            _sync(device)
            construction_seconds = time.perf_counter() - start
            start = time.perf_counter()
            base_tensor, base_norms = _representation(model, device)
            _sync(device)
            transfer_seconds = time.perf_counter() - start
            start = time.perf_counter()
            # Real sampled values under the full-input statistics; repetition
            # changes only the discarded timing workload, never a graph.
            repeat_ids = torch.arange(database_cells, device=device) % p
            tensor, norms = base_tensor[repeat_ids], base_norms[repeat_ids]
            _sync(device)
            expansion_seconds = time.perf_counter() - start
            _sync(device)
            start = time.perf_counter()
            with torch.no_grad():
                block = _distance_block(tensor, norms, 0, q, 0, database_cells, compact=backend == "compact")
                vals, index = torch.topk(block, min(ke, database_cells), dim=1, largest=False, sorted=True)
                # Also exercise one candidate merge as used between real
                # database chunks. Values/indices are timing-only outputs.
                if n > database_chunk:
                    combined = torch.cat((vals, vals), 1)
                    torch.topk(combined, min(ke, combined.shape[1]), dim=1, largest=False, sorted=True)
            _sync(device)
            search_seconds = time.perf_counter() - start
            if repeat:
                construction_times.append(construction_seconds)
                search_times.append(search_seconds)
                transfer_times.append(transfer_seconds)
                expansion_times.append(expansion_seconds)
            del model, tensor, norms, base_tensor, base_norms, repeat_ids, block, vals, index
        construction = float(np.median(construction_times)) * n / p
        search = float(np.median(search_times)) * n * n / (q * database_cells)
        transfer = float(np.median(transfer_times)) * n / p
        costs[backend] = construction + search + transfer
        records[backend] = {
            "pilot_reference_ids": ids.tolist(), "pilot_cells": p, "pilot_query_cells": q,
            "pilot_database_cells": database_cells,
            "pilot_database_repetitions": int(math.ceil(database_cells / p)),
            "timing_database": "sample representations repeated/cropped to rectangular timing shape; all timing outputs discarded",
            "timing_buffer_bytes": int(database_cells * row_width * np.dtype(dtype).itemsize),
            "construction_seconds": construction_times, "search_kernel_seconds": search_times,
            "representation_transfer_and_norm_seconds": transfer_times,
            "timing_buffer_expansion_seconds": expansion_times,
            "projected_construction_seconds": construction, "projected_search_seconds": search,
            "projected_representation_transfer_and_norm_seconds": transfer,
            "projected_total_seconds": costs[backend],
            "projection": "(construction + representation-transfer/norm medians) * N/P + ranked/merged search-kernel median * N^2/(Q*pilot_database_cells)",
            "qualification": "bounded same-reference rectangular timing pilot; timing-only repetition overhead counts toward selector overhead but not projected production cost; matrix shape, transfer, ranking, cancellation fallback and allocator costs can change at full scale",
        }
    return records, costs


def exhaustive_selected_neighbors(model, k_env, *, device="cpu", query_chunk=8,
                                  database_chunk=4096):
    """Exhaustive block search; released Torch top-k tie semantics retained."""
    data = model.factors if isinstance(model, CompactCovet) else model.features
    n, compact = len(data), isinstance(model, CompactCovet)
    ke = n - 1 if k_env is None else min(int(k_env), n - 1)
    if ke < 1 or min(query_chunk, database_chunk) < 1:
        raise ValueError("k_env and chunk sizes must be positive")
    tensor, norms = _representation(model, device)
    indices = np.empty((n, ke), dtype=np.int64)
    distances = np.empty((n, ke), dtype=np.float32)
    fallback_pairs = 0
    with torch.no_grad():
        for start in range(0, n, query_chunk):
            end = min(n, start + query_chunk)
            best_d = tensor.new_empty((end - start, 0))
            best_i = torch.empty((end - start, 0), dtype=torch.long, device=device)
            for lo in range(0, n, database_chunk):
                hi = min(n, lo + database_chunk)
                block = _distance_block(tensor, norms, start, end, lo, hi, compact=compact)
                qids = torch.arange(start, end, device=device)
                local = qids - lo
                valid = (local >= 0) & (local < hi - lo)
                block[torch.arange(end - start, device=device)[valid], local[valid]] = float("inf")
                flag = block <= 64 * torch.finfo(tensor.dtype).eps * torch.maximum(
                    norms[start:end, None] + norms[None, lo:hi], tensor.new_tensor(1.))
                if bool(flag.any()):
                    ij = torch.nonzero(flag)
                    pairs = torch.stack((ij[:, 0] + start, ij[:, 1] + lo), dim=1)
                    if compact and torch.device(device).type == "cuda":
                        stable = torch.empty(len(pairs), dtype=torch.float64, device=device)
                        for a in range(0, len(pairs), 256):
                            p = pairs[a:a + 256]
                            left, right = tensor[p[:, 0]].double(), tensor[p[:, 1]].double()
                            _, qr = torch.linalg.qr(torch.cat((left, right), dim=-1), mode="reduced")
                            rank = tensor.shape[-1]
                            r1, r2 = qr[..., :rank], qr[..., rank:]
                            delta = r1 @ r1.transpose(-1, -2) - r2 @ r2.transpose(-1, -2)
                            stable[a:a + len(p)] = delta.square().sum((-1, -2))
                    elif compact:
                        stable = torch.as_tensor(pair_distances(data, pairs.cpu().numpy(), accumulation="float64"), device=device)
                    else:
                        # Bound temporary pair-by-feature arrays for duplicate
                        # or near-duplicate roots; never allocate all flagged
                        # feature differences simultaneously.
                        stable = torch.empty(len(pairs), dtype=torch.float64, device=device)
                        width = data.shape[1]
                        pair_chunk = max(1, min(256, 2**20 // width))
                        for a in range(0, len(pairs), pair_chunk):
                            p = pairs[a:a + pair_chunk]
                            delta = tensor[p[:, 0]].double() - tensor[p[:, 1]].double()
                            stable[a:a + len(p)] = delta.square().sum(1)
                    block[ij[:, 0], ij[:, 1]] = stable.to(tensor.dtype)
                    fallback_pairs += len(pairs)
                d, ids = torch.topk(block, min(ke, hi - lo), dim=1, largest=False, sorted=True)
                ids += lo
                if best_d.shape[1]:
                    combined_d, combined_i = torch.cat((best_d, d), 1), torch.cat((best_i, ids), 1)
                    best_d, order = torch.topk(combined_d, min(ke, combined_d.shape[1]), dim=1, largest=False, sorted=True)
                    best_i = torch.gather(combined_i, 1, order)
                else:
                    best_d, best_i = d, ids
            indices[start:end] = best_i.cpu().numpy()
            distances[start:end] = best_d.clamp_min(0).cpu().numpy().astype(np.float32)
    return indices, distances, {"stable_pair_evaluations": fallback_pairs,
                                 "search_dtype": str(tensor.dtype),
                                 "representation_device_bytes": int(tensor.numel() * tensor.element_size()),
                                 "search": "exhaustive; released Torch top-k tie semantics",
                                 "query_chunk": query_chunk, "database_chunk": database_chunk}


def _default_budgets(device):
    try:
        import psutil
        host = int(psutil.virtual_memory().available * .7)
    except ImportError:
        host = 4 * 2**30
    accelerator = int(torch.cuda.mem_get_info(device)[0] * .8) if torch.device(device).type == "cuda" else host
    return accelerator, host


def compute_selected_graph(adata, prior, *, mode="auto", device="cpu", dtype="float64",
                           k_spatial=6, covet_gene_num=None, k_env=30,
                           spatial_key="spatial", batch_key="batch", use_layer="log",
                           use_obsm=None, missing_key="missing", observed_label=1,
                           fallback_to_global_if_small_batch=True, copy_when_complete=False,
                           memory_budget_bytes=None, host_memory_budget_bytes=None,
                           chunk_size=256, query_chunk=8, database_chunk=4096,
                           pilot_cells=128, pilot_repeats=2,
                           aot_ref_key="aot_distances_ref", aot_key="aot_distances",
                           store_neighbor_index=True):
    """Build a memory-guarded compact, independent packed-dense or auto graph.

    Return ``(adata, reference, model, info)``. Statistics always use every
    selected reference cell; pilot sampling changes no reference statistics.
    Float64 construction and explicit representation/search dtype apply to
    both backends. Graph storage is float32. Certified zero amendment follows
    candidate retention, matching the existing project policy. No CUDA→CPU
    fallback occurs when CUDA is explicitly requested. At least three
    observed reference cells are required, spatial k is capped at their
    count minus one, and batches need more than k cells to exclude self.
    """
    started = time.perf_counter()
    dtype = _validate_dtype(dtype)
    device = str(torch.device(device))
    if torch.device(device).type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif device != "cpu":
        raise ValueError("device must be cpu, cuda or cuda:N")
    if min(chunk_size, query_chunk, database_chunk, pilot_cells, pilot_repeats) < 1 or (k_env is not None and k_env < 1):
        raise ValueError("Chunk sizes, pilot sizes/repeats and k_env must be positive")
    if mode not in ("auto", "compact", "dense"):
        raise ValueError("mode must be auto, compact or dense")
    missing, observed = prior._get_missing_indices(adata, missing_key, observed_label)
    if len(observed) < 3:
        raise ValueError("At least 3 non-missing reference cells required")
    ref = adata[observed, :].copy() if len(missing) else (adata.copy() if copy_when_complete else adata)
    ids = observed.copy() if len(missing) else np.arange(adata.n_obs, dtype=np.int64)
    ref.obs["original_index"] = ids.astype(np.int64)
    k = min(int(k_spatial), ref.n_obs - 1)
    if k < 2:
        raise ValueError("k_spatial must be at least 2")
    batch = resolve_covet_batch_key(prior, ref, batch_key, k, fallback_to_global_if_small_batch)
    X, genes = prior._select_covet_expression(
        ref, g=ref.n_vars if covet_gene_num is None else int(covet_gene_num),
        use_obsm=use_obsm, use_layer=use_layer, verbose=False)
    X = np.asarray(X)
    if X.dtype != np.float64:
        raise TypeError("Prepare common float64 expression; selection does not silently recast input")
    if not np.isfinite(X).all():
        raise ValueError("Finite expression required")
    estimates = estimate_memory(len(X), X.shape[1], k, k_env=k_env, dtype=dtype, device=device,
                                chunk_size=chunk_size, query_chunk=query_chunk, database_chunk=database_chunk)
    defaults = _default_budgets(device)
    device_budget = defaults[0] if memory_budget_bytes is None else int(memory_budget_bytes)
    host_budget = defaults[1] if host_memory_budget_bytes is None else int(host_memory_budget_bytes)
    feasible = [name for name in ("compact", "dense")
                if estimates[name]["host_bytes"] <= host_budget and estimates[name]["device_bytes"] <= device_budget]
    # Reject impossible runs before spatial graphs/statistics/certificates or
    # either full representation are built.
    if mode != "auto" or len(feasible) <= 1:
        decision = choose_backend(estimates, memory_budget_bytes=device_budget,
                                  host_memory_budget_bytes=host_budget, mode=mode)
    selection_seconds = time.perf_counter() - started
    t = time.perf_counter()
    if batch == -1:
        nn = kneighbors_graph(ref.obsm[spatial_key], n_neighbors=k, mode="connectivity", n_jobs=-1).tocoo().col.reshape(ref.n_obs, k)
    else:
        nn = prior.batch_knn(ref.obsm[spatial_key], ref.obs[batch], k)
    neighbor_seconds = time.perf_counter() - t
    t = time.perf_counter()
    mean, alpha = global_statistics(X, nn, chunk_size=chunk_size)
    statistics_seconds = time.perf_counter() - t
    t = time.perf_counter()
    pilots = {}
    if mode == "auto" and len(feasible) > 1:
        pilots, costs = _pilot(X, nn, mean, alpha, feasible, dtype=dtype, device=device,
                               chunk_size=chunk_size, query_chunk=query_chunk, database_chunk=database_chunk,
                               pilot_cells=pilot_cells, pilot_repeats=pilot_repeats, k_env=k_env)
        decision = choose_backend(estimates, memory_budget_bytes=device_budget,
                                  host_memory_budget_bytes=host_budget, projected_seconds=costs, mode=mode)
    pilot_seconds = time.perf_counter() - t
    decision.update({"pilots": pilots, "pilot_overhead_seconds": pilot_seconds,
                     "memory_estimate_qualification": "additional algorithm allocations; excludes existing AnnData/unrelated process/library state; allocator workspaces estimated, not peak guarantees",
                     "dense_backend": "independent chunked float64 covariance/eigh, weighted upper features; not unmodified native PRISM allocation",
                     "tie_policy": "released Torch top-k; equal-distance ordering not guaranteed across backends/devices/chunks",
                     "zero_policy": POLICY, "zero_policy_order": "after neighbor candidate retention; no refill"})
    t = time.perf_counter()
    model = _construct(X, nn, mean, alpha, decision["selected_backend"], dtype, device, chunk_size)
    _sync(device)
    construction_seconds = time.perf_counter() - t
    t = time.perf_counter()
    idx, dist, diagnostics = exhaustive_selected_neighbors(model, k_env, device=device,
                                                           query_chunk=query_chunk, database_chunk=database_chunk)
    _sync(device)
    search_seconds = time.perf_counter() - t
    t = time.perf_counter()
    ke = idx.shape[1]
    graph = sp.csr_matrix((dist.ravel(), (np.repeat(np.arange(ref.n_obs), ke), idx.ravel())), shape=(ref.n_obs, ref.n_obs))
    ref.obsp[aot_ref_key] = graph
    adata.obsp[aot_key] = prior._remap_subset_graph_to_original(graph, ids, adata.n_obs)
    ref.uns["CovGenes"], ref.uns["COVET_genes"] = genes, genes
    adata.uns.update({"covet_mode": "auto_missing", "covet_missing_indices": missing,
                      "covet_non_missing_indices": observed, "covet_ref_indices": ids,
                      "covet_has_missing": bool(len(missing)), "covet_k_spatial": k,
                      "covet_batch_key": batch, "covet_gene_num": len(genes), "CovGenes": genes,
                      "COVET_genes": genes, "aot_mode": "auto_missing", "aot_ref_indices": ids,
                      "aot_k_env": ke, "aot_key": aot_key, "aot_ref_key": aot_ref_key,
                      "aot_feature_key": None, "covet_selected_backend": decision["selected_backend"]})
    remap_seconds = time.perf_counter() - t
    t = time.perf_counter()
    groups = certified_groups(X, nn, mean)
    zero = apply_certified_zero_contract(adata, ref, prior, groups, aot_ref_key=aot_ref_key,
                                         aot_key=aot_key, store_neighbor_index=store_neighbor_index)
    zero_seconds = time.perf_counter() - t
    timings = {"reference_gene_selection_seconds": selection_seconds,
               "spatial_neighbors_seconds": neighbor_seconds, "shared_statistics_seconds": statistics_seconds,
               "pilot_overhead_seconds": pilot_seconds, "representation_construction_seconds": construction_seconds,
               "exhaustive_search_seconds": search_seconds, "graph_remap_metadata_seconds": remap_seconds,
               "certified_zero_and_neighbor_metadata_seconds": zero_seconds,
               "total_seconds": time.perf_counter() - started}
    decision["selection_overhead_seconds"] = selection_seconds + pilot_seconds
    info = {"mode": "auto_missing", "ref_indices": ids, "missing_indices": missing,
            "non_missing_indices": observed, "has_missing": bool(len(missing)),
            "n_obs_original": adata.n_obs, "n_obs_ref": ref.n_obs, "k_spatial": k,
            "batch_key": batch, "covet_gene_num": len(genes), "CovGenes": genes,
            "spatial_neighbors": nn, "k_env": ke, "aot_key": aot_key, "aot_ref_key": aot_ref_key,
            "aot_feature_key": None, "selection": decision, "timings": timings,
            "diagnostics": diagnostics,
            "zero_contract": {name: value for name, value in zero.items() if not name.startswith("neighbor_")},
            "neighbor_indices": zero["neighbor_indices"], "neighbor_distances": zero["neighbor_distances"]}
    return adata, ref, model, info
