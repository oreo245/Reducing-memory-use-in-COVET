"""Audit one configuration with independent SVD roots and the PRISM consumer.

Validation runs after timing. Numerical limits follow the archived contract;
original and certified-zero graphs are checked separately.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components

from common import workspace_path
ROOT = workspace_path()
from common import load_prior
from prism_compact_io import StoredReference
from prism_zero_contract import certified_groups

SEED = 270927
MEAN_RTOL, MEAN_ATOL = 1e-12, 1e-14
ROOT64_RELATIVE_LIMIT = 1e-8
ROOT_CACHE_CAP_BYTES = 3 * 2**30
POLICIES = ("original", "certified")
DISCREPANCY_FIELDS = [
    "config_id", "tag", "baseline_tag", "policy", "kind", "classification",
    "query_id", "query_cell_id", "query_source_row", "neighbor_id",
    "neighbor_cell_id", "baseline_stored", "method_stored", "baseline_weight",
    "method_weight", "baseline_selected", "method_selected", "independent_distance",
    "exact_cutoff_distance", "fixed_error_bound", "certificate_equal", "evidence",
]


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=serializable), encoding="utf8")


def write_csv(path, records, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def tolerance(distance, energy, precision="float32"):
    if precision == "float64":
        return 1e-10 * np.maximum(energy, 1.0) + 1e-8 * np.abs(distance)
    return 2e-5 * np.maximum(energy, 1.0) + 2e-4 * np.abs(distance)


def unpack(path):
    with np.load(path, allow_pickle=False) as contents:
        return {key: contents[key] for key in contents.files}


def graph_keys(graph):
    rows = np.repeat(np.arange(graph.shape[0], dtype=np.int64), np.diff(graph.indptr))
    return rows, rows * graph.shape[0] + graph.indices


def maximum(values):
    return float(np.max(values)) if np.size(values) else 0.0


def consumer(prior, graph, observed, k):
    try:
        local, ids = prior.prepare_similarity_subset(
            graph, observed, k, device="cpu", verbose=False)
        return ids.numpy()[local.numpy()], None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def valid_neighbor_counts(graph, observed):
    rows, _ = graph_keys(graph)
    observed_mask = np.zeros(graph.shape[0], dtype=bool)
    observed_mask[np.asarray(observed, dtype=np.int64)] = True
    valid = ((graph.data != 0) & np.isfinite(graph.data)
             & (graph.indices != rows) & observed_mask[graph.indices])
    return np.bincount(rows[valid], minlength=graph.shape[0])


class IndependentRoots:
    """Direct float64 roots from SciPy gesvd; no compact backend calls."""

    def __init__(self, expression, neighbors, mean, alpha):
        n, g = expression.shape
        required = n * g * g * 8
        if required > ROOT_CACHE_CAP_BYTES:
            raise MemoryError(f"Independent root cache {required} exceeds fixed 3 GiB cap")
        if alpha < 0 or not np.isfinite(alpha):
            raise ValueError("Independent PSD root requires nonnegative finite ridge")
        print(f"Independent SVD roots: n={n}, g={g}, cache_bytes={required}", flush=True)
        self.roots = np.empty((n, g, g), dtype=np.float64)
        base = np.sqrt(alpha) * np.eye(g)
        for i in range(n):
            a = (expression[neighbors[i]] - mean) / np.sqrt(neighbors.shape[1] - 1)
            _, singular, vh = linalg.svd(a, full_matrices=False, lapack_driver="gesvd")
            self.roots[i] = base + (vh.T * (np.sqrt(singular**2 + alpha) - np.sqrt(alpha))) @ vh
            if (i + 1) % max(1, n // 5) == 0 or i + 1 == n:
                print(f"Independent roots {i + 1}/{n}", flush=True)
        self.energy = np.einsum("nij,nij->n", self.roots, self.roots)

    def distances(self, pairs):
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        values = np.empty(len(pairs), dtype=np.float64)
        g = self.roots.shape[1]
        chunk = max(1, min(128, 32 * 2**20 // (g * g * 8)))
        for lo in range(0, len(pairs), chunk):
            part = pairs[lo:lo + chunk]
            difference = self.roots[part[:, 0]] - self.roots[part[:, 1]]
            values[lo:lo + len(part)] = np.einsum("nij,nij->n", difference, difference)
        return values

    def all_distances(self, row):
        # Retain only this query's vector; never accumulate an N x N cache.
        n, g, _ = self.roots.shape
        values = np.empty(n, dtype=np.float64)
        chunk = max(1, min(1024, 32 * 2**20 // (g * g * 8)))
        for lo in range(0, n, chunk):
            difference = self.roots[lo:lo + chunk] - self.roots[row]
            values[lo:lo + len(difference)] = np.einsum("nij,nij->n", difference, difference)
        values[row] = np.inf
        return values

    def cutoff(self, row, k):
        distances = self.all_distances(row)
        order = np.lexsort((np.arange(len(distances)), distances))
        j = int(order[k - 1])
        return float(distances[j]), j, order[:k].copy()


def pick_baseline(runs, device):
    available = [item for item in runs if item["result"].get("device") == device]
    order = {"packed_sklearn": 0, "packed": 1, "native_full": 2,
             "factor64": 8, "factor32": 9}
    if str(device).startswith("cuda"):
        order["packed"], order["packed_sklearn"] = 0, 1
    return min(available, key=lambda item: (
        order.get(item["result"].get("family"), 10),
        int(item["result"].get("repeat", 0)), item["tag"]))


def analyze(config_id):
    # The same declared prepared-input loader is shared with fresh workers.
    # Its inputs/selected rows/genes are independently checked below.
    from benchmark_worker import load_configuration, load_input
    config = load_configuration(config_id)
    adata = load_input(config)
    prior = load_prior()
    expression = np.asarray(adata.layers["log"], dtype=np.float64)
    n, g = expression.shape
    k = int(config.get("k", config.get("k_spatial", 6)))
    k_env = min(int(config.get("k_env", 30)), n - 1)
    k_top = int(config.get("k_top", 5))
    cell_ids = np.asarray(adata.obs_names, dtype=str)
    source_rows = (np.asarray(adata.obs["source_row"], dtype=np.int64)
                   if "source_row" in adata.obs else np.arange(n))
    gene_ids = np.asarray(adata.var_names, dtype=str)
    frozen_root_ids = np.load(ROOT / config["root_ids"], allow_pickle=False)
    frozen_pairs = np.load(ROOT / config["pairs"], allow_pickle=False)
    frozen_observed = np.load(ROOT / config["observed_ids"], allow_pickle=False)
    discrepancies, metrics, runs, hashes = [], [], [], {}

    def issue(tag, baseline="", policy="", kind="", classification="other", i=None, j=None, **details):
        item = {"config_id": config_id, "tag": tag, "baseline_tag": baseline,
                "policy": policy, "kind": kind, "classification": classification}
        if i is not None and 0 <= int(i) < n:
            item.update(query_id=int(i), query_cell_id=str(cell_ids[int(i)]),
                        query_source_row=int(source_rows[int(i)]))
        if j is not None and 0 <= int(j) < n:
            item.update(neighbor_id=int(j), neighbor_cell_id=str(cell_ids[int(j)]))
        item.update(details)
        discrepancies.append(item)

    for result_path in sorted((ROOT / "runs").glob("*/result.json")):
        result = json.loads(result_path.read_text(encoding="utf8"))
        if result.get("config_id") != config_id:
            continue
        folder = result_path.parent
        entry = {"tag": folder.name, "folder": folder, "result": result, "graphs": {}, "saved": {}}
        try:
            entry["contract"] = unpack(folder / "contract.npz")
            entry["root_checks"] = unpack(folder / "root_checks.npz")
            for policy in POLICIES:
                entry["graphs"][policy] = sparse.load_npz(folder / f"graph_{policy}.npz").tocsr()
                entry["saved"][policy] = unpack(folder / f"indices_{policy}.npz")
            for path in [result_path, folder / "contract.npz", folder / "root_checks.npz",
                         *[folder / f"graph_{policy}.npz" for policy in POLICIES],
                         *[folder / f"indices_{policy}.npz" for policy in POLICIES]]:
                hashes[str(path.relative_to(ROOT))] = sha256(path)
            runs.append(entry)
        except Exception as exc:
            issue(folder.name, kind="worker_artifacts", evidence=f"{type(exc).__name__}: {exc}")
            metrics.append({"config_id": config_id, "tag": folder.name,
                            "status": "artifacts_unavailable", "qualified_compatibility": False})
    if not runs:
        raise ValueError(f"No complete worker artifacts available for {config_id}")

    preferred = [item for item in runs if item["result"].get("family") in {"packed_sklearn", "packed", "native_full"}]
    anchor = preferred[0] if preferred else runs[0]
    reference = anchor["contract"]
    reference_mean = np.asarray(reference["mean"], dtype=np.float64)
    reference_alpha = float(reference["alpha"])
    reference_neighbors = np.asarray(reference["spatial_neighbors"], dtype=np.int64)
    input_mean = expression.mean(axis=0)
    resolved_batch = prior._resolve_batch_key_for_covet(adata, "batch", k, True)
    if resolved_batch == -1:
        from sklearn.neighbors import kneighbors_graph
        spatial = kneighbors_graph(adata.obsm["spatial"], n_neighbors=k,
                                  mode="connectivity", n_jobs=-1).tocoo().col.reshape(n, k)
    else:
        spatial = prior.batch_knn(adata.obsm["spatial"], adata.obs[resolved_batch], k)
    alpha_terms = []
    for lo in range(0, n, 256):
        centered = expression[spatial[lo:lo + 256]] - input_mean
        alpha_terms.append(float(np.sum(centered.sum(axis=2)**2, dtype=np.float64) / (k - 1)))
    import math
    input_alpha = 1e-5 * math.fsum(alpha_terms) / (n * g * g)
    expected_groups = certified_groups(expression, spatial, input_mean)
    reference_valid = (
        np.array_equal(reference_neighbors, spatial)
        and np.allclose(reference_mean, input_mean, rtol=MEAN_RTOL, atol=MEAN_ATOL)
        and np.isclose(reference_alpha, input_alpha, rtol=MEAN_RTOL, atol=MEAN_ATOL))
    if not reference_valid:
        issue(anchor["tag"], kind="reference_input_contract", classification="Wrong preprocessing/reference/index mapping",
              evidence="Native anchor spatial IDs/mean/ridge do not match independently recomputed prepared-input statistics")
        write_csv(ROOT / "results" / f"discrepancies_{config_id}.csv", discrepancies, DISCREPANCY_FIELDS)
        raise ValueError("Reference anchor contract failed; numerical comparisons must not hide a preprocessing mismatch")

    oracle = IndependentRoots(expression, spatial, input_mean, reference_alpha)
    proof_keys = np.unique(np.concatenate([graph_keys(item["graphs"]["original"])[1] for item in runs]))
    proof_pairs = np.column_stack((proof_keys // n, proof_keys % n))
    print(f"Independent direct-root distances for {len(proof_pairs)} retained union edges", flush=True)
    proof_distances = oracle.distances(proof_pairs)
    proof_bounds = tolerance(proof_distances, oracle.energy[proof_pairs[:, 0]] + oracle.energy[proof_pairs[:, 1]])
    baselines = {device: pick_baseline(runs, device) for device in {item["result"].get("device") for item in runs}}

    # Compute independent exact cutoffs only where any graph disagrees in support.
    disputed_rows = set()
    for item in runs:
        baseline = baselines[item["result"].get("device")]
        left = graph_keys(baseline["graphs"]["original"])[1]
        right = graph_keys(item["graphs"]["original"])[1]
        disputed_rows.update((np.setxor1d(left, right) // n).tolist())
    print(f"Disputed graph query rows={len(disputed_rows)}; root bytes streamed by exact cutoff scans approximately {len(disputed_rows) * oracle.roots.nbytes}", flush=True)
    cutoffs = {int(i): oracle.cutoff(int(i), k_env) for i in sorted(disputed_rows)}
    root_ids_seen, sample_pairs_seen = None, None

    for item in runs:
        tag, result, contract, checks = item["tag"], item["result"], item["contract"], item["root_checks"]
        print(f"Audit {tag}: original and shared-rule graph/consumer", flush=True)
        baseline = baselines[result.get("device")]
        exact_checks = {
            "reference_ids_identical": np.array_equal(contract["reference_ids"], np.arange(n)),
            "gene_ids_identical": np.array_equal(np.asarray(contract["gene_ids"], dtype=str), gene_ids),
            "cell_ids_identical": np.array_equal(np.asarray(contract["cell_ids"], dtype=str), cell_ids),
            "source_rows_identical": np.array_equal(contract["source_rows"], source_rows),
            "spatial_neighbor_ids_identical": np.array_equal(contract["spatial_neighbors"], spatial),
            "zero_groups_identical": np.array_equal(contract["zero_groups"], expected_groups),
        }
        stats_ok = (np.allclose(contract["mean"], reference_mean, rtol=MEAN_RTOL, atol=MEAN_ATOL)
                    and np.isclose(float(contract["alpha"]), reference_alpha, rtol=MEAN_RTOL, atol=MEAN_ATOL))
        mapping_ok = bool(all(exact_checks.values()) and stats_ok)
        if not mapping_ok:
            issue(tag, baseline["tag"], kind="reference_contract", classification="Wrong preprocessing/reference/index mapping",
                  evidence=json.dumps({**{key: bool(value) for key, value in exact_checks.items()}, "statistics_ok": bool(stats_ok)}))
        roots_at = np.asarray(checks["root_ids"], dtype=np.int64)
        pairs = np.asarray(checks["pair_ids"], dtype=np.int64)
        if root_ids_seen is None:
            root_ids_seen, sample_pairs_seen = roots_at.copy(), pairs.copy()
        selection_ok = (np.array_equal(roots_at, frozen_root_ids) and np.array_equal(pairs, frozen_pairs)
                        and np.array_equal(roots_at, root_ids_seen) and np.array_equal(pairs, sample_pairs_seen))
        if not selection_ok:
            issue(tag, kind="fixed_validation_selection", classification="Wrong preprocessing/reference/index mapping",
                  evidence="Recorded root IDs/sample pairs differ across runs of one frozen configuration")
        exact_roots = oracle.roots[roots_at]
        root_relative = np.linalg.norm(checks["roots"] - exact_roots, axis=(1, 2)) / np.maximum(np.linalg.norm(exact_roots, axis=(1, 2)), np.finfo(float).tiny)
        family = result.get("family", "")
        precision = "float64" if family == "factor64" else "float32"
        roots_ok = family != "factor64" or bool(np.all(root_relative <= ROOT64_RELATIVE_LIMIT))
        for row in np.flatnonzero((root_relative > ROOT64_RELATIVE_LIMIT) if family == "factor64" else np.zeros(len(roots_at), bool)):
            issue(tag, kind="independent_root", classification="Distance error beyond the numerical bound", i=roots_at[row],
                  fixed_error_bound=ROOT64_RELATIVE_LIMIT, evidence=f"root relative error {root_relative[row]:.17g}")
        exact_pairs = oracle.distances(pairs)
        pair_bounds = tolerance(exact_pairs, oracle.energy[pairs[:, 0]] + oracle.energy[pairs[:, 1]], precision)
        pair_error = np.abs(np.asarray(checks["pair_distances"]) - exact_pairs)
        for row in np.flatnonzero(pair_error > pair_bounds):
            i, j = pairs[row]
            issue(tag, kind="independent_pair", classification="Distance error beyond the numerical bound", i=i, j=j,
                  method_weight=float(checks["pair_distances"][row]), independent_distance=float(exact_pairs[row]),
                  fixed_error_bound=float(pair_bounds[row]), evidence="Fixed recorded sample; direct SciPy-SVD root difference")
        sidecar_ok = None
        sidecar = next((item["folder"] / name for name in ("reference", "sidecar") if (item["folder"] / name / "contract.npz").exists()), None)
        if sidecar is None and family in {"factor64", "factor32"} and int(result.get("repeat", 0)) == 0:
            sidecar_ok = False
            issue(tag, kind="saved_factor_access", classification="Other", evidence="Required representative factor sidecar is absent")
        if sidecar is not None:
            stored = StoredReference(sidecar)
            restored_roots = stored.roots(roots_at)
            restored_pairs = stored.distances(pairs)
            expected_pair_values = np.asarray(checks["pair_distances"]).copy()
            certified = expected_groups[pairs[:, 0]] == expected_groups[pairs[:, 1]]
            expected_pair_values[certified] = 0.0
            sidecar_ok = bool(np.array_equal(restored_roots, checks["roots"])
                              and np.array_equal(restored_pairs, expected_pair_values)
                              and np.array_equal(stored.contract["reference_original_ids"], contract["reference_ids"])
                              and np.array_equal(stored.contract["reference_cell_names"].astype(str), cell_ids)
                              and np.array_equal(stored.contract["gene_names"].astype(str), gene_ids)
                              and np.array_equal(stored.contract["spatial_neighbors"], spatial))
            if not sidecar_ok:
                issue(tag, kind="saved_factor_access", classification="Wrong preprocessing/reference/index mapping",
                      evidence="Loaded sidecar roots/distances or identity mapping differs from worker diagnostics")

        for policy in POLICIES:
            graph, saved = item["graphs"][policy], item["saved"][policy]
            base_graph, base_saved = baseline["graphs"][policy], baseline["saved"][policy]
            rows, keys = graph_keys(graph)
            _, base_keys = graph_keys(base_graph)
            positions = np.searchsorted(proof_keys, keys)
            td, bounds = proof_distances[positions], proof_bounds[positions]
            weight_error = np.abs(graph.data.astype(float) - td)
            for loc in np.flatnonzero(weight_error > bounds):
                issue(tag, baseline["tag"], policy, "stored_weight", "Distance error beyond the numerical bound",
                      i=rows[loc], j=graph.indices[loc], method_weight=float(graph.data[loc]),
                      independent_distance=float(td[loc]), fixed_error_bound=float(bounds[loc]),
                      evidence="Direct independent SciPy-SVD root difference; unchanged float32 graph bound")
            intersection, method_ix, base_ix = np.intersect1d(keys, base_keys, return_indices=True)
            match_error = np.abs(graph.data[method_ix].astype(float) - base_graph.data[base_ix])
            matched_bounds = 2 * bounds[method_ix]
            support_diff = np.setxor1d(keys, base_keys)
            meaningful_boundary = 0
            for i in disputed_rows:
                sl = slice(graph.indptr[i], graph.indptr[i + 1])
                cutoff_distance, cutoff_id, _ = cutoffs[i]
                cutoff_bound = float(tolerance(cutoff_distance, oracle.energy[i] + oracle.energy[cutoff_id]))
                meaningful_boundary += int(np.sum(td[sl] - cutoff_distance > bounds[sl] + cutoff_bound))
            for key in support_diff:
                i, j = divmod(int(key), n)
                pos = int(np.searchsorted(proof_keys, key))
                d, bound = float(proof_distances[pos]), float(proof_bounds[pos])
                cutoff_distance, cutoff_id, _ = cutoffs[i]
                cutoff_bound = float(tolerance(cutoff_distance, oracle.energy[i] + oracle.energy[cutoff_id]))
                limit = bound + cutoff_bound
                tie = abs(d - cutoff_distance) <= limit
                category = "Distance-equivalent cutoff tie" if tie else ("Distance error beyond the numerical bound" if d > cutoff_distance + limit else "Other")
                left_pos, right_pos = np.searchsorted(base_keys, key), np.searchsorted(keys, key)
                left_present = left_pos < len(base_keys) and base_keys[left_pos] == key
                right_present = right_pos < len(keys) and keys[right_pos] == key
                issue(tag, baseline["tag"], policy, "graph_support", category, i=i, j=j,
                      baseline_stored=bool(left_present), method_stored=bool(right_present),
                      baseline_weight=float(base_graph.data[left_pos]) if left_present else None,
                      method_weight=float(graph.data[right_pos]) if right_present else None,
                      independent_distance=d, exact_cutoff_distance=cutoff_distance, fixed_error_bound=limit,
                      certificate_equal=bool(expected_groups[i] == expected_groups[j]),
                      evidence="Full candidate scan for this disputed query; no distance rounding or new tolerance")
            shape_ok = graph.shape == (n, n)
            stored_rows_ok = bool(np.all(np.diff(graph.indptr) == k_env))
            nonnegative = bool(np.isfinite(graph.data).all() and np.all(graph.data >= 0))
            self_count = int(np.sum(rows == graph.indices))
            observed = np.asarray(saved["observed_target_ids"], dtype=np.int64)
            observed_ok = np.array_equal(observed, frozen_observed)
            if not observed_ok:
                issue(tag, baseline["tag"], policy, "observed_target_selection", "Wrong preprocessing/reference/index mapping",
                      evidence="Saved target-observed IDs differ from the frozen selection file")
            actual, actual_error = consumer(prior, graph, observed, k_top)
            base_actual, base_error = consumer(prior, base_graph, base_saved["observed_target_ids"], k_top)
            saved_actual = saved["consumer_global_neighbors"]
            saved_errors = result.get("consumer_errors", {})
            saved_error = saved_errors.get(policy)
            replay_ok = bool((actual_error is not None and actual_error == saved_error)
                             or (actual_error is None and saved_error is None and np.array_equal(actual, saved_actual)))
            if not replay_ok:
                issue(tag, baseline["tag"], policy, "consumer_replay", "Wrong preprocessing/reference/index mapping",
                      evidence=f"Saved vs freshly replayed consumer mismatch; saved_error={saved_error!r}, replay_error={actual_error!r}")
            counts = valid_neighbor_counts(graph, observed)
            if actual_error is not None:
                affected = np.flatnonzero(counts < k_top)
                for i in affected:
                    issue(tag, baseline["tag"], policy, "consumer_failure", "Insufficient usable neighbors", i=i,
                          evidence=f"{int(counts[i])} usable candidates for k_top={k_top}; {actual_error}")
                if not len(affected):
                    issue(tag, baseline["tag"], policy, "consumer_failure", "Other", evidence=actual_error)
            differing_rows = None
            if actual is not None and base_actual is not None:
                differing = np.flatnonzero(np.any(actual != base_actual, axis=1))
                differing_rows = int(len(differing))
                for i in differing:
                    method_set, baseline_set = set(actual[i].tolist()), set(base_actual[i].tolist())
                    differences = method_set ^ baseline_set
                    # An ordered mismatch with the same members remains visible.
                    if not differences:
                        differences = method_set
                    for j in sorted(differences):
                        key = i * n + j
                        left_pos, right_pos = np.searchsorted(base_keys, key), np.searchsorted(keys, key)
                        left_present = left_pos < len(base_keys) and base_keys[left_pos] == key
                        right_present = right_pos < len(keys) and keys[right_pos] == key
                        lw = float(base_graph.data[left_pos]) if left_present else None
                        rw = float(graph.data[right_pos]) if right_present else None
                        direct = float(oracle.distances([[i, j]])[0])
                        zero_difference = left_present and right_present and ((lw == 0) != (rw == 0))
                        changed_ids = sorted(method_set ^ baseline_set)
                        changed_d = oracle.distances([[i, t] for t in changed_ids]) if changed_ids else np.array([direct])
                        changed_b = tolerance(changed_d, oracle.energy[i] + oracle.energy[changed_ids]) if changed_ids else np.array([float(tolerance(direct, oracle.energy[i] + oracle.energy[j]))])
                        low, high = int(np.argmin(changed_d)), int(np.argmax(changed_d))
                        equivalent = float(changed_d[high] - changed_d[low]) <= float(changed_b[high] + changed_b[low])
                        category = "Zero-edge behavior" if zero_difference else ("Distance-equivalent cutoff tie" if equivalent else "Other")
                        # A zero membership change can displace a normal next neighbor.
                        if not zero_difference:
                            for t in changed_ids:
                                key_t = i * n + t
                                lp, rp = np.searchsorted(base_keys, key_t), np.searchsorted(keys, key_t)
                                if lp < len(base_keys) and rp < len(keys) and base_keys[lp] == key_t and keys[rp] == key_t and ((base_graph.data[lp] == 0) != (graph.data[rp] == 0)):
                                    category = "Zero-edge behavior"
                                    break
                        issue(tag, baseline["tag"], policy, "consumer_selection", category, i=i, j=j,
                              baseline_stored=bool(left_present), method_stored=bool(right_present), baseline_weight=lw, method_weight=rw,
                              baseline_selected=j in baseline_set, method_selected=j in method_set,
                              independent_distance=direct, fixed_error_bound=float(tolerance(direct, oracle.energy[i] + oracle.energy[j])),
                              certificate_equal=bool(expected_groups[i] == expected_groups[j]),
                              evidence="Actual released global-ID selection; changed candidates independently evaluated")
            neighbor_indices, neighbor_values = np.asarray(saved["neighbors"]), np.asarray(saved["distances"])
            metadata_ok = False
            if neighbor_indices.shape == neighbor_values.shape and neighbor_indices.shape[0] == n:
                valid = neighbor_indices >= 0
                exported_rows = np.broadcast_to(np.arange(n)[:, None], neighbor_indices.shape)[valid]
                exported_keys = exported_rows * n + neighbor_indices[valid]
                order = np.argsort(exported_keys)
                metadata_ok = bool(np.array_equal(exported_keys[order], keys)
                                   and np.array_equal(neighbor_values[valid][order], graph.data))
            if not metadata_ok:
                issue(tag, baseline["tag"], policy, "neighbor_metadata", "Wrong preprocessing/reference/index mapping",
                      evidence="Saved explicit neighbor metadata does not reproduce stored CSR membership and weights")
            amended_exact = None
            if policy == "certified":
                raw = item["graphs"]["original"]
                same = expected_groups[rows] == expected_groups[graph.indices]
                amended_exact = bool(np.array_equal(raw.indices, graph.indices) and np.array_equal(raw.indptr, graph.indptr)
                                     and np.all(graph.data[same] == 0) and np.array_equal(raw.data[~same], graph.data[~same]))
                if not amended_exact:
                    issue(tag, baseline["tag"], policy, "shared_rule", "Other", evidence="Weights/membership violate the existing certificate-only amendment")
            graph_ok = bool(shape_ok and stored_rows_ok and nonnegative and not self_count
                            and maximum(weight_error / bounds) <= 1 and meaningful_boundary == 0)
            consumer_equal = actual is not None and base_actual is not None and differing_rows == 0
            baseline_is_reference = baseline["result"].get("family") in {"packed", "packed_sklearn", "native_full"}
            reported_roundtrip = result.get("save_load", {})
            roundtrip_ok = bool(reported_roundtrip and all(reported_roundtrip.values()))
            row = {
                "config_id": config_id, "tag": tag, "baseline_tag": baseline["tag"], "policy": policy,
                "family": family, "device": result.get("device"), "repeat": result.get("repeat"),
                "n": n, "g": g, "k_spatial": k, "k_env": k_env, "k_top": k_top,
                "status": "consumer_failure" if actual_error else "completed", "worker_status": result.get("status"), **exact_checks,
                "mean_max_absolute_difference": maximum(np.abs(contract["mean"] - reference_mean)),
                "ridge_absolute_difference": abs(float(contract["alpha"]) - reference_alpha),
                "reference_contract_passed": mapping_ok, "fixed_sample_selection_identical": bool(selection_ok),
                "root_sample_count": len(roots_at), "root_max_relative_error": maximum(root_relative),
                "float64_root_gate_applied": family == "factor64", "pair_count": len(pairs),
                "pair_max_absolute_error": maximum(pair_error), "pair_max_tolerance_ratio": maximum(pair_error / pair_bounds),
                "pair_precision_bound": precision, "sidecar_present": sidecar is not None, "sidecar_exact_access_passed": sidecar_ok,
                "graph_shape_ok": shape_ok, "nnz_including_zeros": graph.nnz,
                "stored_zero_edges": int(np.sum(graph.data == 0)), "every_row_has_k_stored_edges": stored_rows_ok,
                "self_edges": self_count, "finite_nonnegative_weights": nonnegative,
                "support_symmetric_difference": len(support_diff), "exact_support_equal_baseline": len(support_diff) == 0,
                "edge_recall_vs_baseline": len(intersection) / max(len(base_keys), 1),
                "matched_weight_max_absolute_difference": maximum(match_error),
                "matched_weight_max_combined_bound_ratio": maximum(match_error / matched_bounds),
                "graph_max_absolute_error_vs_svd": maximum(weight_error),
                "graph_max_tolerance_ratio": maximum(weight_error / bounds),
                "meaningful_boundary_substitutions": meaningful_boundary,
                "weak_components": connected_components(graph, directed=True, connection="weak")[0],
                "consumer_error": actual_error, "baseline_consumer_error": base_error,
                "consumer_rows_differ": differing_rows, "consumer_rows_exactly_equal": bool(consumer_equal),
                "saved_consumer_replay_passed": replay_ok, "neighbor_metadata_passed": metadata_ok,
                "frozen_observed_ids_identical": bool(observed_ok), "worker_graph_roundtrip_passed": roundtrip_ok,
                "baseline_is_released_reference": baseline_is_reference,
                "shared_rule_changes_only_certified_weights": amended_exact,
                "numerical_graph_compatibility": graph_ok,
                "qualified_compatibility": bool(result.get("status") == "complete" and mapping_ok and selection_ok and observed_ok and roots_ok and maximum(pair_error / pair_bounds) <= 1
                                                and graph_ok and replay_ok and metadata_ok and roundtrip_ok and baseline_is_reference and consumer_equal
                                                and sidecar_ok is not False and amended_exact is not False),
            }
            metrics.append(row)

    baseline_validity = {(row.get("tag"), row.get("policy")): bool(row.get("qualified_compatibility", False)) for row in metrics}
    for row in metrics:
        if "policy" in row:
            row["baseline_validation_passed"] = baseline_validity.get((row["baseline_tag"], row["policy"]), False)
            row["qualified_compatibility"] = bool(row["qualified_compatibility"] and row["baseline_validation_passed"])
    output = ROOT / "results"
    # Preserve a previous audit when later repetitions are added and reanalyzed.
    paths = [output / f"compatibility_{config_id}.csv", output / f"discrepancies_{config_id}.csv",
             output / f"analysis_{config_id}.json", output / f"independent_{config_id}.npz"]
    existing = [path for path in paths if path.exists()]
    if existing:
        history = output / "analysis_history" / (config_id + "_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        history.mkdir(parents=True)
        for path in existing:
            shutil.copy2(path, history / path.name)
    write_csv(paths[0], metrics)
    write_csv(paths[1], discrepancies, DISCREPANCY_FIELDS)
    np.savez_compressed(paths[3], edge_pairs=proof_pairs, edge_distances=proof_distances,
                        edge_float32_bounds=proof_bounds, root_energy=oracle.energy,
                        root_ids=root_ids_seen, pair_ids=sample_pairs_seen,
                        pair_distances=oracle.distances(sample_pairs_seen),
                        disputed_query_ids=np.asarray(sorted(disputed_rows), dtype=np.int64),
                        disputed_query_cutoffs=np.asarray([cutoffs[i][0] for i in sorted(disputed_rows)]))
    missing_artifact_runs = sum(row.get("status") == "artifacts_unavailable" for row in metrics)
    original_rows = [row for row in metrics if row.get("policy") == "original"]
    certified_rows = [row for row in metrics if row.get("policy") == "certified"]
    summary = {
        "config_id": config_id, "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runs_analyzed": len(runs), "policy_rows": len(metrics), "discrepancy_records": len(discrepancies),
        "artifact_incomplete_runs": missing_artifact_runs,
        "all_original_consumers_equal": bool(original_rows) and missing_artifact_runs == 0 and all(row.get("consumer_rows_exactly_equal", False) for row in original_rows),
        "all_certified_consumers_equal": bool(certified_rows) and missing_artifact_runs == 0 and all(row.get("consumer_rows_exactly_equal", False) for row in certified_rows),
        "all_certified_qualified": bool(certified_rows) and missing_artifact_runs == 0 and all(row.get("qualified_compatibility", False) for row in certified_rows),
        "independent_root_bytes": oracle.roots.nbytes, "independent_union_edges": len(proof_keys),
        "exact_boundary_queries": len(disputed_rows), "reference_anchor": anchor["tag"],
        "baselines_by_device": {str(key): value["tag"] for key, value in baselines.items()},
        "input_mean_max_difference": maximum(np.abs(reference_mean - input_mean)),
        "input_ridge_absolute_difference": abs(reference_alpha - input_alpha),
        "fixed_seed": SEED, "numerical_bounds": {"mean_rtol": MEAN_RTOL, "mean_atol": MEAN_ATOL,
            "root64_relative": ROOT64_RELATIVE_LIMIT, "pair64": "1e-10*max(energy,1)+1e-8*abs(d)",
            "float32_and_saved_graph": "2e-5*max(energy,1)+2e-4*abs(d)"},
        "source": "Independent SciPy gesvd roots and direct Frobenius differences; actual released sparse consumer",
        "analysis_runtime_excluded_from_worker_timings": True, "artifact_sha256": hashes,
    }
    write_json(paths[2], summary)
    print(json.dumps(summary, default=serializable), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config-id", required=True)
    args = parser.parse_args()
    import psutil
    import torch
    from threadpoolctl import threadpool_limits
    process = psutil.Process()
    from common import limit_cpu_affinity
    limit_cpu_affinity(process, 4)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with threadpool_limits(limits=4):
            analyze(args.config_id)
    except Exception as exc:
        write_json(ROOT / "results" / f"analysis_{args.config_id}_error.json", {
            "config_id": args.config_id, "status": "analysis_failed", "error": f"{type(exc).__name__}: {exc}",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        raise


if __name__ == "__main__":
    main()
