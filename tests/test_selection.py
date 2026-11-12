"""Independent oracles, memory decisions and operational auto-backend checks."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

from covet_compact.prism import load_prior
from covet_compact import selection


def data(n=24, g=8, *, constant=False, missing=False):
    rng = np.random.default_rng(93821)
    x = rng.lognormal(size=(n, g))
    obj = ad.AnnData(x, obs=pd.DataFrame({"batch": np.zeros(n, dtype=int)},
                                        index=[f"c{i}" for i in range(n)]),
                      var=pd.DataFrame(index=[f"g{i}" for i in range(g)]))
    obj.layers["log"] = np.ones_like(x) if constant else np.log1p(x)
    obj.obsm["spatial"] = rng.normal(size=(n, 2))
    if missing:
        obj.obs["missing"] = 1
        obj.obs.loc[["c1", "c7", "c20"], "missing"] = 0
    return obj


def build(obj, mode, **kwargs):
    return selection.compute_selected_graph(obj, load_prior(), mode=mode,
        k_spatial=4, k_env=None, chunk_size=5, query_chunk=3, database_chunk=7,
        memory_budget_bytes=2**30, host_memory_budget_bytes=2**30, **kwargs)


def test_memory_estimate_dimensions_precision_and_device():
    estimates = selection.estimate_memory(74132, 243, 6, dtype="float32", device="cuda")
    assert estimates["dense"]["representation_bytes"] == 74132 * (243 * 244 // 2) * 4
    assert estimates["compact"]["representation_bytes"] == 74132 * 243 * 6 * 4
    assert estimates["dense"]["device_bytes"] > estimates["compact"]["device_bytes"]
    double = selection.estimate_memory(74132, 243, 6, dtype="float64", device="cuda")
    assert double["dense"]["representation_bytes"] == 2 * estimates["dense"]["representation_bytes"]
    cpu = selection.estimate_memory(20, 2, 4, device="cpu", k_env=None)
    assert all(item["device_bytes"] == 0 for item in cpu.values())
    assert cpu["dense"]["representation_bytes"] < cpu["compact"]["representation_bytes"]


def test_choose_backend_memory_gates_precede_timing():
    estimates = {"compact": {"host_bytes": 100, "device_bytes": 50},
                 "dense": {"host_bytes": 1000, "device_bytes": 500}}
    result = selection.choose_backend(estimates, memory_budget_bytes=100,
                                      host_memory_budget_bytes=200)
    assert result["selected_backend"] == "compact"
    assert result["feasible"] == {"compact": True, "dense": False}
    with pytest.raises(MemoryError, match="Neither"):
        selection.choose_backend(estimates, memory_budget_bytes=10, host_memory_budget_bytes=200)
    with pytest.raises(MemoryError, match="Requested dense"):
        selection.choose_backend(estimates, memory_budget_bytes=100, host_memory_budget_bytes=200, mode="dense")
    with pytest.raises(ValueError, match="requires pilot"):
        selection.choose_backend(estimates, memory_budget_bytes=1000, host_memory_budget_bytes=2000)
    result = selection.choose_backend(estimates, memory_budget_bytes=1000,
                                      host_memory_budget_bytes=2000,
                                      projected_seconds={"compact": 5., "dense": 1.})
    assert result["selected_backend"] == "dense"
    with pytest.raises(ValueError, match="finite"):
        selection.choose_backend(estimates, memory_budget_bytes=1000,
                                 host_memory_budget_bytes=2000,
                                 projected_seconds={"compact": float("nan"), "dense": 1.})


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_fixed_backends_against_independent_covariance_root_oracle(dtype):
    outputs = {}
    for mode in ("compact", "dense"):
        obj, ref, model, info = build(data(missing=True), mode, dtype=dtype)
        ids = np.arange(ref.n_obs)
        x = np.asarray(ref.layers["log"])
        centered = x[info["spatial_neighbors"]] - x.mean(axis=0)
        covariance = centered.swapaxes(-1, -2) @ centered / 3
        independent_alpha = covariance.mean() * 1e-5
        covariance += independent_alpha * np.eye(x.shape[1])
        values, vectors = np.linalg.eigh(covariance)
        roots = (vectors * np.sqrt(np.maximum(values, 0))[:, None, :]) @ vectors.swapaxes(-1, -2)
        np.testing.assert_allclose(model.mean, x.mean(axis=0), rtol=2e-15, atol=1e-16)
        np.testing.assert_allclose(model.alpha, independent_alpha, rtol=1e-14, atol=1e-16)
        np.testing.assert_allclose(model.roots(ids), roots, rtol=2e-5 if dtype == "float32" else 1e-8, atol=2e-7 if dtype == "float32" else 1e-10)
        pairs = np.array([[0, 1], [4, 8], [2, 2]])
        oracle = ((roots[pairs[:, 0]] - roots[pairs[:, 1]])**2).sum((1, 2))
        np.testing.assert_allclose(model.distances(pairs), oracle, rtol=3e-5 if dtype == "float32" else 1e-9, atol=2e-6 if dtype == "float32" else 1e-10)
        graph = ref.obsp["aot_distances_ref"]
        assert graph.nnz == ref.n_obs * (ref.n_obs - 1)
        assert not np.any(graph.indices == np.repeat(np.arange(ref.n_obs), np.diff(graph.indptr)))
        assert graph.dtype == np.float32
        assert info["selection"]["requested_mode"] == mode
        assert info["selection"]["pilots"] == {}
        assert model.metadata["construction_dtype"] == "float64"
        assert not set(("COVET", "COVET_SQRT", "COVET_AOT_FEATURE")) & set(ref.obsm)
        np.testing.assert_array_equal(info["ref_indices"], np.delete(np.arange(24), [1, 7, 20]))
        assert obj.obsp["aot_distances"].shape == (24, 24)
        missing = np.array([1, 7, 20])
        assert obj.obsp["aot_distances"][missing].nnz == 0
        outputs[mode] = graph
    np.testing.assert_array_equal(outputs["compact"].indices, outputs["dense"].indices)
    np.testing.assert_allclose(outputs["compact"].data, outputs["dense"].data,
                               rtol=3e-5 if dtype == "float32" else 2e-6,
                               atol=3e-6 if dtype == "float32" else 1e-7)


def test_dense_construction_is_independent_and_chunked(monkeypatch):
    calls = []
    original = np.linalg.eigh
    def checked(matrix):
        calls.append(matrix.shape)
        assert len(matrix) <= 5
        assert matrix.shape[1:] == (8, 8)
        return original(matrix)
    monkeypatch.setattr(selection.np.linalg, "eigh", checked)
    def forbidden(*args, **kwargs):
        raise AssertionError("Dense construction must not reconstruct compact factors")
    monkeypatch.setattr(selection, "compact_factors", forbidden)
    _, _, model, _ = build(data(), "dense")
    assert len(calls) == 5
    assert isinstance(model, selection.DenseCovet)


def test_auto_uses_actual_same_reference_pilots_and_reproduces_selected_fixed_mode():
    obj, ref, model, info = build(data(), "auto", pilot_cells=12, pilot_repeats=1)
    decision = info["selection"]
    assert set(decision["pilots"]) == {"compact", "dense"}
    assert decision["selected_backend"] == min(decision["projected_seconds"], key=decision["projected_seconds"].get)
    assert decision["pilot_overhead_seconds"] > 0
    assert decision["selection_overhead_seconds"] >= decision["pilot_overhead_seconds"]
    for pilot in decision["pilots"].values():
        assert pilot["pilot_cells"] == 12
        assert pilot["pilot_reference_ids"][0] == 0
        assert pilot["pilot_reference_ids"][-1] == 23
        assert len(pilot["construction_seconds"]) == 1
        assert pilot["construction_seconds"][0] > 0
        assert pilot["search_kernel_seconds"][0] > 0
    fixed, fixed_ref, fixed_model, fixed_info = build(data(), decision["selected_backend"])
    np.testing.assert_array_equal(ref.obsp["aot_distances_ref"].data, fixed_ref.obsp["aot_distances_ref"].data)
    np.testing.assert_array_equal(info["spatial_neighbors"], fixed_info["spatial_neighbors"])
    np.testing.assert_array_equal(model.mean, fixed_model.mean)
    assert model.alpha == fixed_model.alpha
    assert info["timings"]["total_seconds"] >= sum(value for key, value in info["timings"].items() if key != "total_seconds")


def test_impossible_budget_rejects_before_representation_or_pilot(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Must reject before computation")
    monkeypatch.setattr(selection, "_construct", forbidden)
    monkeypatch.setattr(selection, "_pilot", forbidden)
    with pytest.raises(MemoryError, match="Neither"):
        selection.compute_selected_graph(data(), load_prior(), mode="auto",
                                          host_memory_budget_bytes=1, memory_budget_bytes=0)


def test_automatic_single_feasible_backend_skips_pilots():
    options = dict(k_spatial=4, k_env=5, chunk_size=5, query_chunk=3, database_chunk=7)
    estimates = selection.estimate_memory(24, 20, 4, k_env=5, chunk_size=5, query_chunk=3, database_chunk=7)
    budget = estimates["compact"]["host_bytes"]
    assert estimates["dense"]["host_bytes"] > budget
    _, _, _, info = selection.compute_selected_graph(data(g=20), load_prior(), mode="auto",
            memory_budget_bytes=2**30, host_memory_budget_bytes=budget, **options)
    assert info["selection"]["selected_backend"] == "compact"
    assert info["selection"]["pilots"] == {}


def test_constant_ties_preserve_released_zero_edge_consumer_failure():
    prior = load_prior()
    graphs = []
    for mode in ("compact", "dense", "auto"):
        obj, ref, _, info = build(data(constant=True), mode, pilot_cells=8, pilot_repeats=1)
        graph = obj.obsp["aot_distances"]
        assert graph.nnz == 24 * 23
        assert np.count_nonzero(graph.data) == 0
        assert info["selection"]["zero_policy_order"] == "after neighbor candidate retention; no refill"
        assert info["zero_contract"]["reference_equivalence_classes"] == 1
        with pytest.raises(ValueError):
            prior.prepare_similarity_subset(graph, np.arange(24), 5, device="cpu", verbose=False)
        graphs.append(graph)
    np.testing.assert_array_equal(graphs[0].indices, graphs[1].indices)


def test_rejects_unsupported_precision_and_unavailable_cuda():
    obj = data()
    obj.layers["log"] = obj.layers["log"].astype("float32")
    with pytest.raises(TypeError, match="float64"):
        build(obj, "compact")
    with pytest.raises(ValueError, match="dtype"):
        build(data(), "compact", dtype="float16")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA requested"):
            build(data(), "compact", device="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("mode", ["compact", "dense", "auto"])
def test_cuda_is_actual_and_matches_cpu_pair_oracle(mode):
    _, ref, model, info = build(data(), mode, device="cuda", pilot_cells=8, pilot_repeats=1)
    _, cpu_ref, cpu_model, _ = build(data(), info["selection"]["selected_backend"])
    assert model.metadata["construction_device"] == "cuda"
    np.testing.assert_allclose(model.roots([0, 3, 9]), cpu_model.roots([0, 3, 9]), rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(ref.obsp["aot_distances_ref"].data,
                               cpu_ref.obsp["aot_distances_ref"].data, rtol=1e-5, atol=1e-6)
