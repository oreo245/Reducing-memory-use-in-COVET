"""Independent full-candidate refinement, precision and sparse-row contracts."""

import numpy as np
import pytest
import scipy.sparse as sp

from covet_compact.core import global_statistics
from covet_compact.refinement import refine_neighbor_rows
from prism_zero_contract import certified_groups


def example():
    rng = np.random.default_rng(5470)
    x = rng.normal(size=(10, 4)).astype(np.float64)
    nn = (np.arange(10)[:, None] + np.array([1, 2, 3])) % 10
    mean, alpha = global_statistics(x, nn)
    cols = (np.arange(10)[:, None] + np.array([5, 6])) % 10
    graph = sp.csr_matrix((np.full(20, 8., dtype=np.float32),
                           cols.ravel(), np.arange(0, 21, 2)), shape=(10, 10))
    return x, nn, mean, alpha, graph


def oracle(x, nn, mean, alpha):
    centered = (x[nn] - mean) / np.sqrt(nn.shape[1] - 1)
    covariance = centered.swapaxes(-1, -2) @ centered + alpha * np.eye(x.shape[1])
    vals, vecs = np.linalg.eigh(covariance)
    roots = (vecs * np.sqrt(np.maximum(vals, 0))[:, None]) @ vecs.swapaxes(-1, -2)
    groups = certified_groups(x, nn, mean)
    _, first = np.unique(groups, return_index=True)
    return roots[first[groups]], groups


def test_refinement_full_scan_matches_independent_dense_eigh_and_recovers_omitted():
    x, nn, mean, alpha, graph = example()
    roots, _ = oracle(x, nn, mean, alpha)
    out, info = refine_neighbor_rows(x, nn, mean, alpha, graph, [0, 3, 8], database_chunk=3)
    recovered = False
    for row in (0, 3, 8):
        ds = ((roots - roots[row])**2).sum((1, 2))
        ds[row] = np.inf
        expected = np.lexsort((np.arange(len(x)), ds))[:2]
        begin, end = out.indptr[row:row + 2]
        np.testing.assert_array_equal(out.indices[begin:end], expected)
        np.testing.assert_allclose(out.data[begin:end], ds[expected], rtol=1e-11, atol=1e-12)
        recovered |= bool(set(expected) - set(graph.indices[graph.indptr[row]:graph.indptr[row + 1]]))
    assert recovered
    assert out.dtype == np.float64
    assert info["candidate_pairs_scanned"] == 3 * 9
    assert info["rows_refined"] == 3


def test_only_requested_rows_change_and_input_is_not_mutated():
    x, nn, mean, alpha, graph = example()
    original = graph.copy()
    out, _ = refine_neighbor_rows(x, nn, mean, alpha, graph, [4])
    np.testing.assert_array_equal(graph.data, original.data)
    np.testing.assert_array_equal(graph.indices, original.indices)
    np.testing.assert_array_equal(out.indptr, original.indptr)
    for row in set(range(len(x))) - {4}:
        a, b = graph.indptr[row:row + 2]
        np.testing.assert_array_equal(out.indices[a:b], graph.indices[a:b])
        np.testing.assert_array_equal(out.data[a:b], graph.data[a:b])


def test_certified_positive_ties_use_lowest_id_across_chunks():
    # Rows 0/1 and 2/5 have identical neighborhood multisets; query 3 differs.
    x = np.array([[0.], [0.], [1.], [2.], [3.], [5.]], dtype=np.float64)
    nn = np.array([[2, 3], [3, 2], [0, 1], [0, 4], [0, 2], [0, 1]])
    mean, alpha = global_statistics(x, nn)
    graph = sp.csr_matrix(([9., 9., 9., 9.], [5, 2, 1, 0],
                           [0, 0, 0, 0, 4, 4, 4]), shape=(6, 6))
    outputs = []
    for chunk in (1, 2, 5):
        out, _ = refine_neighbor_rows(x, nn, mean, alpha, graph, [3], database_chunk=chunk)
        # The positive tied class 0/1 straddles the retention cutoff.
        roots, groups = oracle(x, nn, mean, alpha)
        distances = ((roots - roots[3])**2).sum((1, 2))
        distances[3] = np.inf
        expected = np.lexsort((np.arange(6), distances))[:4]
        assert groups[0] == groups[1]
        assert distances[0] > 0
        np.testing.assert_array_equal(expected, [4, 2, 5, 0])
        np.testing.assert_array_equal(out.indices, expected)
        assert out.data[1] == out.data[2] > 0
        outputs.append(out)
    for out in outputs[1:]:
        np.testing.assert_array_equal(out.indices, outputs[0].indices)
        np.testing.assert_array_equal(out.data, outputs[0].data)


def test_near_unequal_distances_are_not_rounded_or_bucketed():
    x = np.array([[0.], [-10.], [5. - 1e-12], [3.], [1.], [1. + 1e-12], [0.]], dtype=np.float64)
    nn = np.array([[3, 6], [0, 4], [0, 5], [1, 2], [1, 3], [1, 3], [1, 2]])
    mean = x.mean(axis=0)
    graph = sp.csr_matrix(([9.], [1], [0, 1, 1, 1, 1, 1, 1, 1]), shape=(7, 7))
    out, _ = refine_neighbor_rows(x, nn, mean, 0., graph, [0])
    roots, _ = oracle(x, nn, mean, 0.)
    ds = ((roots - roots[0])**2).sum((1, 2))
    ds[0] = np.inf
    assert 0 < ds[1] - ds[2] < 1e-10
    assert out.indices.tolist() == [2]  # Smaller ID 1 must not win this near tie.
    np.testing.assert_allclose(out.data, ds[[2]], rtol=1e-12, atol=1e-15)


def test_certified_zero_edges_are_retained_without_refill_and_self_excluded():
    x = np.ones((5, 2), dtype=np.float64)
    nn = (np.arange(5)[:, None] + np.array([1, 2])) % 5
    mean, alpha = global_statistics(x, nn)
    graph = sp.csr_matrix(([1., 1.], [3, 4], [0, 2, 2, 2, 2, 2]), shape=(5, 5))
    out, info = refine_neighbor_rows(x, nn, mean, alpha, graph, [0])
    assert out.nnz == 2
    assert out.indices.tolist() == [1, 2]
    assert out.data.tolist() == [0., 0.]
    assert info["certified_stored_pairs"] == 2
    after_consumer_zero_removal = out.copy()
    after_consumer_zero_removal.eliminate_zeros()
    assert after_consumer_zero_removal.nnz == 0


def test_memory_refusal_happens_before_any_svd_or_certificate(monkeypatch):
    import covet_compact.refinement as refinement
    def forbidden(*args, **kwargs):
        raise AssertionError("Budget must reject before certificate/SVD")
    monkeypatch.setattr(refinement, "_principal_root", forbidden)
    monkeypatch.setattr(refinement, "certified_groups", forbidden)
    with pytest.raises(MemoryError, match="max_distance_bytes"):
        refine_neighbor_rows(*example(), [0, 1], max_distance_bytes=1)


def test_empty_query_returns_float64_copy_without_root_work():
    x, nn, mean, alpha, graph = example()
    out, info = refine_neighbor_rows(x, nn, mean, alpha, graph, [], max_distance_bytes=1)
    np.testing.assert_array_equal(out.data, graph.data)
    np.testing.assert_array_equal(out.indices, graph.indices)
    assert out is not graph and out.dtype == np.float64
    assert info["candidate_pairs_scanned"] == info["root_evaluations"] == 0


def test_integer_graph_is_rejected_before_untouched_values_can_lose_precision():
    x, nn, mean, alpha, graph = example()
    graph.data = graph.data.astype(np.int64)
    graph.data[0] = 2**53 + 1  # Float64 cannot retain this unrequested-row value.
    with pytest.raises(TypeError, match="Graph weights must be float32 or float64"):
        refine_neighbor_rows(x, nn, mean, alpha, graph, [3])
    assert graph.data[0] == 2**53 + 1


@pytest.mark.parametrize("bad", ["precision", "mean", "nonfinite", "neighbors_float", "neighbor_self",
                                 "neighbor_repeat", "neighbor_bound", "ridge", "query_float", "query_repeat",
                                 "query_bound", "graph_shape", "graph_nonfinite", "chunk"])
def test_malformed_inputs_fail_clearly(bad):
    x, nn, mean, alpha, graph = example()
    queries, options = [0], {}
    if bad == "precision": x = x.astype(np.float32)
    elif bad == "mean": mean = mean[:-1]
    elif bad == "nonfinite": x[0, 0] = np.nan
    elif bad == "neighbors_float": nn = nn.astype(float)
    elif bad == "neighbor_self": nn[0, 0] = 0
    elif bad == "neighbor_repeat": nn[0, 0] = nn[0, 1]
    elif bad == "neighbor_bound": nn[0, 0] = len(x)
    elif bad == "ridge": alpha = -1.
    elif bad == "query_float": queries = [0.]
    elif bad == "query_repeat": queries = [0, 0]
    elif bad == "query_bound": queries = [len(x)]
    elif bad == "graph_shape": graph = graph[:-1]
    elif bad == "graph_nonfinite": graph.data[0] = np.inf
    elif bad == "chunk": options["database_chunk"] = 0
    with pytest.raises((ValueError, TypeError)):
        refine_neighbor_rows(x, nn, mean, alpha, graph, queries, **options)
