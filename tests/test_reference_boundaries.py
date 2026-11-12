"""Spatial reference boundaries shared by the adapter and backend selector."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from covet_compact.prism import load_prior
from covet_compact.core import CompactCovet
from covet_compact.selection import compute_selected_graph
from prism_compact_adapter import compute_compact_covet


def reference(n, batches=None):
    rng = np.random.default_rng(271828)
    x = np.log1p(rng.lognormal(size=(n, 4)))
    obj = ad.AnnData(x, obs=pd.DataFrame(
        {"batch": np.zeros(n, dtype=int) if batches is None else batches},
        index=[f"cell_{i}" for i in range(n)],
    ))
    obj.layers["log"] = x.copy()
    obj.obsm["spatial"] = rng.normal(size=(n, 2))
    return obj


def build(api, obj, **kwargs):
    if api == "adapter":
        return compute_compact_covet(obj, load_prior(), **kwargs)
    return compute_selected_graph(obj, load_prior(), mode="compact", k_env=2,
                                  device="cpu", **kwargs)


@pytest.mark.parametrize("api", ["adapter", "selector"])
@pytest.mark.parametrize("n", [3, 6])
def test_spatial_k_is_capped_to_available_nonself_reference(api, n):
    _, ref, model, info = build(api, reference(n), k_spatial=6)
    assert info["k_spatial"] == n - 1
    neighbors = info["spatial_neighbors"]
    np.testing.assert_array_equal(np.sort(neighbors, axis=1),
        np.stack([np.delete(np.arange(n), i) for i in range(n)]))
    centered = ref.layers["log"][neighbors] - ref.layers["log"].mean(axis=0)
    covariance = centered.swapaxes(-1, -2) @ centered / (n - 2)
    covariance += model.alpha * np.eye(ref.n_vars)
    np.testing.assert_allclose(model.covariances(np.arange(n)), covariance,
                               rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("api", ["adapter", "selector"])
def test_exactly_k_cells_per_batch_uses_global_fallback(api):
    _, _, _, info = build(api, reference(12, np.repeat([0, 1], 6)), k_spatial=6)
    assert info["batch_key"] == -1
    neighbors = info["spatial_neighbors"]
    assert neighbors.shape == (12, 6)
    assert not np.any(neighbors == np.arange(12)[:, None])
    # Six non-self neighbors cannot all come from the five available batchmates.
    batches = np.repeat([0, 1], 6)
    assert np.all(np.any(batches[neighbors] != batches[:, None], axis=1))


@pytest.mark.parametrize("api", ["adapter", "selector"])
def test_exactly_k_cells_per_batch_refuses_when_fallback_is_disabled(api):
    with pytest.raises(ValueError, match="more than k_spatial=6 cells"):
        build(api, reference(12, np.repeat([0, 1], 6)), k_spatial=6,
              fallback_to_global_if_small_batch=False)


@pytest.mark.parametrize("api", ["adapter", "selector"])
def test_valid_batches_keep_all_spatial_neighbors_within_batch(api):
    batches = np.repeat([0, 1], 7)
    _, _, _, info = build(api, reference(14, batches), k_spatial=6)
    assert info["batch_key"] == "batch"
    neighbors = info["spatial_neighbors"]
    assert not np.any(neighbors == np.arange(14)[:, None])
    np.testing.assert_array_equal(batches[neighbors],
                                  np.repeat(batches[:, None], 6, axis=1))


@pytest.mark.parametrize("api", ["adapter", "selector"])
def test_too_few_source_observed_references_are_rejected(api):
    obj = reference(8)
    obj.obs["missing"] = [1, 1, 0, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="At least 3 non-missing reference cells"):
        build(api, obj, k_spatial=6)


@pytest.mark.parametrize("api", ["adapter", "selector"])
def test_k_cap_uses_observed_reference_size_and_preserves_original_ids(api):
    obj = reference(8)
    obj.obs["missing"] = [1, 0, 0, 1, 0, 0, 0, 1]
    _, ref, _, info = build(api, obj, k_spatial=6)
    assert ref.n_obs == 3 and info["k_spatial"] == 2
    np.testing.assert_array_equal(info["ref_indices"], [0, 3, 7])
    np.testing.assert_array_equal(np.sort(info["spatial_neighbors"], axis=1),
                                  [[1, 2], [0, 2], [0, 1]])


@pytest.mark.parametrize("api", ["adapter", "core"])
def test_fitting_rejects_integer_storage_that_would_truncate_factors(api):
    obj = reference(8)
    with pytest.raises(ValueError, match="Factor storage dtype must be float32 or float64"):
        if api == "adapter":
            compute_compact_covet(obj, load_prior(), k_spatial=3, dtype="int32")
        else:
            CompactCovet.fit(obj.layers["log"], obj.obsm["spatial"],
                             obj.obs["batch"].to_numpy(), k=3, dtype="int32")
