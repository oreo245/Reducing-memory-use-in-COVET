"""Regression characterization of the released consumer and existing amendment.

Expected source failures and tie limitations are part of the contract, not fixes.
The only real-data check reuses old stored G254 CPU graphs and selections.
"""
from pathlib import Path
import hashlib
import inspect
import json
import os

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

from covet_compact.prism import load_prior
from covet_compact.core import CompactCovet, compact_factors, pair_distances
from prism_compact_adapter import compute_compact_covet, compute_compact_aot
from prism_zero_contract import (
    POLICY, certified_groups, certified_pair_distances,
    certificate_from_reference, apply_certified_zero_contract,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = Path(os.environ["COVET_CACHED_EVIDENCE"]).resolve() if os.environ.get("COVET_CACHED_EVIDENCE") else None


@pytest.fixture(scope="session")
def prior():
    module = load_prior()
    import prism_zero_contract
    import prism_compact_adapter
    import covet_compact.core
    for item in [prism_zero_contract, prism_compact_adapter, covet_compact.core]:
        assert Path(item.__file__).resolve().is_relative_to(Path(covet_compact.core.__file__).resolve().parents[1])
    assert Path(module.__file__).resolve().is_relative_to(Path(covet_compact.core.__file__).resolve().parents[1])
    return module


def consumer(prior, graph, observed=None, k=1):
    if observed is None:
        observed = np.arange(graph.shape[0])
    selected, observed_tensor = prior.prepare_similarity_subset(
        graph, observed, k, device="cpu", verbose=False)
    return observed_tensor.numpy()[selected.numpy()]


def stored_matrix(array):
    """Store every supplied value, including zeros and positive diagonal."""
    array = np.asarray(array, dtype=np.float32)
    n = len(array)
    return sparse.csr_matrix((array.ravel(), np.tile(np.arange(n), n),
                              np.arange(0, n*n+1, n)), shape=(n, n))


def tiny_graph():
    return stored_matrix([[.001, 0, 1e-30, 2],
                          [1, .001, 2, 3],
                          [1, 2, .001, 3],
                          [1, 2, 3, .001]])


def small(kind="ordinary"):
    rng = np.random.default_rng(270927)
    x = rng.lognormal(size=(24, 8))
    obj = ad.AnnData(x, obs=pd.DataFrame({"batch": np.zeros(24, dtype=int)},
                        index=[f"cell{i}" for i in range(24)]),
                    var=pd.DataFrame(index=[f"g{i}" for i in range(8)]))
    obj.layers["log"] = np.log1p(x)
    obj.obsm["spatial"] = rng.normal(size=(24, 2))
    if kind == "constant":
        obj.layers["log"][:] = 1.0
    elif kind == "duplicate":
        obj.layers["log"][:12] = np.arange(1, 9)[None, :]
        obj.layers["log"][12:] = 2 * np.arange(1, 9)[None, :]
        obj.obsm["spatial"] = np.concatenate([
            np.tile([0., 0.], (12, 1)), np.tile([100., 100.], (12, 1))])
    return obj


def build(prior, kind, family):
    obj = small(kind)
    if family == "native":
        obj, ref, info = prior.compute_covet(
            obj, k_spatial=6, covet_gene_num=8, copy_when_complete=True,
            batch_size=256, verbose=False)
        obj, ref, _ = prior.compute_aot(
            obj, ref, k_env=23, device="cpu", use_chunking=True,
            chunk_size=24, aot_feature_key=None, verbose=False)
        model = None
    else:
        obj, ref, model, info = compute_compact_covet(
            obj, prior, k_spatial=6, covet_gene_num=8, copy_when_complete=True)
        obj, ref, _ = compute_compact_aot(obj, ref, model, prior,
                                         k_env=23, device="cpu")
    return obj, ref, model, info


def test_distinct_neighborhoods_graph_and_actual_consumer(prior, observe):
    native, nr, _, _ = build(prior, "ordinary", "native")
    compact, cr, model, info = build(prior, "ordinary", "factor64")
    groups = certificate_from_reference(cr, prior, info)
    assert len(np.unique(groups)) == compact.n_obs
    left, right = native.obsp["aot_distances"], compact.obsp["aot_distances"]
    assert np.array_equal(left.indptr, right.indptr)
    assert np.array_equal(left.indices, right.indices)
    assert left.nnz == 24 * 23
    np.testing.assert_allclose(left.data, right.data, rtol=4e-5, atol=4e-6)
    original = consumer(prior, left, k=5)
    alternative = consumer(prior, right, k=5)
    assert np.array_equal(original, alternative)
    roots = model.roots(np.arange(24))
    direct = ((roots[:, None] - roots[None, :]) ** 2).sum(axis=(2, 3))
    np.fill_diagonal(direct, np.inf)
    oracle = np.argsort(direct, axis=1, kind="stable")[:, :5]
    assert np.array_equal(alternative, oracle)
    assert not np.any(original == np.arange(24)[:, None])
    observe(n=24, g=8, k_spatial=6, k_env=23, k_top=5,
            unique_certificates=24, selected_rows_equal=24,
            graph_max_absolute_error=float(np.max(np.abs(left.data-right.data))))


def test_certificate_identical_reordered_sign_and_signed_zero(observe):
    x = np.array([[1., 2.], [3., 0.], [-1., -2.], [-3., -0.],
                  [8., 4.], [7., 1.]])
    nn = np.array([[0, 1], [1, 0], [2, 3], [3, 2], [4, 5], [5, 4]])
    mean = np.zeros(2)
    groups = certified_groups(x, nn, mean)
    assert np.array_equal(groups, [0, 0, 0, 0, 1, 1])
    cov = np.stack([x[ids].T @ x[ids] for ids in nn])
    assert np.array_equal(cov[0], cov[1]) and np.array_equal(cov[0], cov[2])
    observe(groups=groups.tolist(), signed_zero_normalized=True)


@pytest.mark.parametrize("bad_input", ["float32_expression", "float32_mean", "nonfinite"])
def test_certificate_rejects_unsupported_inputs(bad_input):
    x = np.array([[1., 0.], [2., 3.]])
    mean = np.zeros(2)
    if bad_input == "float32_expression":
        x = x.astype(np.float32)
    elif bad_input == "float32_mean":
        mean = mean.astype(np.float32)
    else:
        x[0, 0] = np.nan
    with pytest.raises(ValueError if bad_input == "nonfinite" else TypeError):
        certified_groups(x, np.array([[0, 1], [1, 0]]), mean)


def test_equal_covariance_not_always_certified(observe):
    # Global mean is exactly zero; both length-four neighborhoods have sumsq 4.
    x = np.array([1., 1., 1., 1., 2., 0., 0., 0., -2., -2., -2., 0.])[:, None]
    nn = np.tile([0, 1, 2, 3], (len(x), 1))
    nn[1] = [4, 5, 6, 7]
    assert x.mean() == 0
    groups = certified_groups(x, nn, x.mean(axis=0))
    covariance = [x[ids].T @ x[ids] / 3 for ids in nn[:2]]
    assert np.array_equal(covariance[0], covariance[1])
    assert groups[0] != groups[1]
    observe(equal_covariance=float(covariance[0][0, 0]),
            distinct_certificate_ids=groups[:2].tolist(),
            limitation="Sufficient certificate is incomplete for equal sums of outer products.")


def test_stable_factor_distance_and_certificate_are_separate(observe):
    a = np.array([[1., 2., 3.], [3., 1., 2.]])
    factors = compact_factors(np.stack([a, a[::-1], a + 1e-7]), .01)
    model = CompactCovet(factors, .01, np.zeros(3))
    pairs = np.array([[0, 0], [0, 1], [0, 2]])
    raw = pair_distances(factors, pairs, accumulation="float64")
    amended = certified_pair_distances(model, pairs, np.array([0, 0, 1]),
                                       accumulation="float64")
    assert raw[0] == 0 and np.isfinite(raw).all() and (raw >= 0).all()
    assert raw[2] > 0
    assert np.array_equal(amended[:2], [0, 0])
    assert amended[2] == raw[2]
    observe(raw_distances=raw.tolist(), certified_distances=amended.tolist(),
            note="Existing QR fallback stabilizes cancellation; it is not the equality certificate.")


def test_zero_tiny_positive_and_absent_edges(prior, observe):
    graph = tiny_graph()
    tiny = consumer(prior, graph)
    explicit = graph.copy()
    explicit.data[(np.repeat(np.arange(4), np.diff(explicit.indptr)) == 0)
                  & (explicit.indices == 2)] = 0
    zero = consumer(prior, explicit)
    absent = explicit.copy()
    absent.eliminate_zeros()
    assert tiny[0, 0] == 2 and zero[0, 0] == 3
    assert np.array_equal(zero, consumer(prior, absent))
    assert graph.nnz == 16  # The released consumer copies before dropping zeros.
    observe(tiny_positive=float(graph[0, 2]), tiny_selected=int(tiny[0, 0]),
            zero_selected=int(zero[0, 0]), absent_same_as_explicit_zero=True)


def test_sparse_save_load_and_neighbor_export_preserve_zero(prior, tmp_path, observe):
    graph = tiny_graph()
    obj = ad.AnnData(np.zeros((4, 1)))
    obj.obsp["aot_distances"] = graph
    indices, distances = prior._save_aot_neighbor_index_matrix(obj)
    assert indices[0, 0] == 1 and distances[0, 0] == 0
    assert consumer(prior, graph)[0, 0] == 2
    path = tmp_path / "zero_and_tiny.npz"
    prior.save_aot_matrix(obj, str(path), verbose=False)
    restored = sparse.load_npz(path)
    for attr in ["indptr", "indices", "data"]:
        assert np.array_equal(getattr(graph, attr), getattr(restored, attr))
    assert np.array_equal(consumer(prior, graph), consumer(prior, restored))
    observe(nnz=graph.nnz, explicit_zeros=int(np.count_nonzero(graph.data == 0)),
            exported_first_neighbor=1, consumer_first_neighbor=2,
            sparse_round_trip_exact=True)


def test_remap_precision_and_zero_storage(prior, observe):
    source = sparse.csr_matrix((np.array([0., 1e-30, 1e-50]),
                               ([0, 1, 2], [1, 2, 0])), shape=(3, 3))
    mapped = prior._remap_subset_graph_to_original(source, [4, 1, 3], 5)
    assert mapped.dtype == np.float32 and mapped.nnz == 3
    assert mapped[4, 1] == 0 and mapped[1, 3] > 0 and mapped[3, 4] == 0
    observe(stored_dtype=str(mapped.dtype), nnz=mapped.nnz,
            float64_1e_minus_50_underflows_to_zero=True)


def test_self_nonfinite_and_observed_index_mapping(prior, observe):
    graph = tiny_graph()
    selected = consumer(prior, graph, observed=[3, 2, 1, 0])
    assert np.array_equal(selected[:, 0], [2, 0, 0, 0])
    assert not np.any(selected == np.arange(4)[:, None])
    graph.data[(np.repeat(np.arange(4), np.diff(graph.indptr)) == 0)
               & (graph.indices == 2)] = np.nan
    assert consumer(prior, graph)[0, 0] == 3
    observe(positive_self_edges_excluded=True, nonfinite_edges_excluded=True,
            reversed_observed_indices_correct=True)


def test_sparse_ties_are_repeatable_but_depend_on_csr_order(prior, observe):
    n = 5
    columns = np.concatenate([np.arange(n)[np.arange(n) != i][::-1] for i in range(n)])
    graph = sparse.csr_matrix((np.ones(len(columns)), columns,
                              np.arange(0, len(columns)+1, n-1)), shape=(n, n))
    assert not graph.has_sorted_indices
    before = consumer(prior, graph, k=2)
    assert np.array_equal(before, consumer(prior, graph, k=2))
    ordered = graph.copy()
    ordered.sort_indices()
    after = consumer(prior, ordered, k=2)
    assert np.array_equal(before[0], [4, 3])
    assert np.array_equal(after[0], [1, 2])
    assert not np.array_equal(before, after)
    observe(unsorted_row0=before[0].tolist(), sorted_row0=after[0].tolist(),
            same_csr_repeatable=True, universal_cell_id_tie_rule=False)


def test_native_topk_ties_have_no_cross_backend_guarantee(prior, observe):
    n = 8
    obj = ad.AnnData(np.zeros((n, 1)))
    roots = np.zeros((n, n, n), dtype=np.float32)
    roots[np.arange(n), np.arange(n), np.arange(n)] = 1
    obj.obsm["COVET_SQRT"] = roots
    config = prior.AOTGraphConfig(k_env=2, backend="torch", device="cpu",
                                  verbose=False, store_feature_key=None)
    first = prior.build_aot_knn_graph(obj.copy(), config).obsp[config.store_key]
    second = prior.build_aot_knn_graph(obj.copy(), config).obsp[config.store_key]
    assert np.array_equal(first.indices, second.indices)
    assert np.array_equal(first.data, np.full(n*2, 2, dtype=np.float32))
    selected = consumer(prior, first, k=2)
    assert not np.any(selected == np.arange(n)[:, None])
    assert "not guaranteed to be stable" in torch.topk.__doc__
    assert "torch.topk(" in inspect.getsource(prior.build_aot_knn_graph)
    observe(repeated_cpu_graph_identical=True, selected_row0=selected[0].tolist(),
            native_tie_guarantee=False,
            source="local torch.topk docstring: tied indices not guaranteed stable")


def test_dense_and_sparse_zero_consumers_are_different(prior, observe):
    graph = stored_matrix(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="fewer than k_top"):
        consumer(prior, graph)
    dense = consumer(prior, graph.toarray())
    assert dense.shape == (4, 1) and not np.any(dense == np.arange(4)[:, None])
    # Dense path lacks sparse's insufficient-neighbor check and returns masked self.
    dense_all = consumer(prior, graph.toarray(), k=4)
    assert all(i in dense_all[i] for i in range(4))
    observe(sparse_all_zero="ValueError", dense_all_zero="returns zero-weight neighbors",
            dense_k_equal_n_can_include_masked_self=True)


def test_amendment_changes_only_certified_stored_weights(prior, observe):
    obj = ad.AnnData(np.zeros((4, 1)))
    ref = obj.copy()
    ref.obs["original_index"] = np.arange(4)
    original = tiny_graph()
    ref.obsp["aot_distances_ref"] = original
    groups = np.array([0, 1, 0, 2])
    before = consumer(prior, original)
    details = apply_certified_zero_contract(obj, ref, prior, groups)
    changed = ref.obsp["aot_distances_ref"]
    rows = np.repeat(np.arange(4), np.diff(original.indptr))
    mask = groups[rows] == groups[original.indices]
    assert np.array_equal(changed.indices, original.indices)
    assert np.array_equal(changed.indptr, original.indptr)
    assert np.array_equal(changed.data[~mask], original.data[~mask])
    assert np.all(changed.data[mask] == 0)
    assert obj.uns["aot_zero_policy"] == POLICY
    assert before[0, 0] == 2 and consumer(prior, obj.obsp["aot_distances"])[0, 0] == 3
    assert original[0, 2] > 0
    observe(certified_stored_pairs=details["certified_stored_pairs"],
            positive_weights_changed=details["positive_weights_changed_to_exact_zero"],
            no_edges_added_or_removed=True, original_graph_unchanged=True)


@pytest.mark.parametrize("kind", ["constant", "duplicate"])
@pytest.mark.parametrize("family", ["native", "factor64"])
def test_constant_and_duplicate_consumer_failures_preserved(prior, kind, family, observe):
    obj, ref, model, info = build(prior, kind, family)
    graph = obj.obsp["aot_distances"]
    try:
        raw = consumer(prior, graph, k=5)
        raw_outcome = {"selected_shape": list(raw.shape)}
    except ValueError as exc:
        raw_outcome = {"error": str(exc)}
    groups = certificate_from_reference(ref, prior, info)
    assert len(np.unique(groups)) == 1
    details = apply_certified_zero_contract(obj, ref, prior, groups)
    amended = obj.obsp["aot_distances"]
    assert amended.nnz == 24*23 and np.all(amended.data == 0)
    with pytest.raises(ValueError, match="24 rows have fewer than k_top=5") as failure:
        consumer(prior, amended, k=5)
    if kind == "constant":
        assert "error" in raw_outcome
    observe(raw_consumer=raw_outcome, amended_consumer_error=str(failure.value),
            raw_zero_edges=int(np.count_nonzero(graph.data == 0)),
            amended_zero_edges=amended.nnz,
            changed_positive_weights=details["positive_weights_changed_to_exact_zero"],
            limitation="Duplicate raw rounding outcomes are recorded, not assumed platform-invariant.")


def test_cached_merfish_graphs_actual_consumer_replay(prior, observe):
    if EVIDENCE is None:
        pytest.skip("Set COVET_CACHED_EVIDENCE to an external archived fixture to replay this optional check.")
    folder = EVIDENCE / "results" / "compat_g254"
    files = [folder / f"{family}_cpu.npz" for family in ["native_full", "factor64"]]
    files += [folder / f"{family}_cpu_consumer.npz" for family in ["native_full", "factor64"]]
    group_path = EVIDENCE / "results" / "certified_zero" / "groups_g254.npy"
    files.append(group_path)
    if not all(p.exists() for p in files):
        pytest.fail("COVET_CACHED_EVIDENCE is set but required cached graph files are missing.")
    hashes = {str(p.relative_to(EVIDENCE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    groups = np.load(group_path, allow_pickle=False)
    observed = np.flatnonzero(np.random.default_rng(270927).random(2378) >= .1)
    raw = {}
    amended = {}
    differences = {}
    for family in ["native_full", "factor64"]:
        graph = sparse.load_npz(folder / f"{family}_cpu.npz")
        saved = np.load(folder / f"{family}_cpu_consumer.npz")["global_neighbors"]
        raw[family] = consumer(prior, graph, observed=observed, k=5)
        assert np.array_equal(raw[family], saved)
        obj = ad.AnnData(np.zeros((2378, 1)))
        ref = obj.copy()
        ref.obs["original_index"] = np.arange(2378)
        ref.obsp["aot_distances_ref"] = graph
        details = apply_certified_zero_contract(obj, ref, prior, groups)
        amended[family] = consumer(prior, obj.obsp["aot_distances"], observed=observed, k=5)
        assert np.array_equal(graph.indices, obj.obsp["aot_distances"].indices)
        differences[family] = details["positive_weights_changed_to_exact_zero"]
    raw_bad = np.flatnonzero(np.any(raw["native_full"] != raw["factor64"], axis=1))
    assert np.array_equal(raw_bad, [458, 1540])  # Recorded G254 CPU limitation.
    assert np.array_equal(amended["native_full"], amended["factor64"])
    assert groups[458] == groups[1540]
    observe(reused_files_sha256=hashes, n=2378, g=254, k_env=30, k_top=5,
            original_disagreement_rows=raw_bad.tolist(), amended_identical_rows=2378,
            changed_positive_weights=differences,
            graph_construction_rerun=False, actual_released_consumer_rerun=True)
