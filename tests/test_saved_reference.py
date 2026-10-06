"""Check dense access and persistence against independently formed covariances."""
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import eigh

from covet_compact.core import CompactCovet
from covet_compact.prism import load_prior
from prism_compact_adapter import compute_compact_covet
from prism_compact_io import StoredReference, save_reference
from prism_zero_contract import certificate_from_reference


def reference():
    random = np.random.default_rng(74613)
    expression = random.lognormal(size=(24, 8))
    obj = ad.AnnData(expression,
                    obs=pd.DataFrame({'batch': np.zeros(24, dtype=int),
                                      'missing': np.ones(24, dtype=int),
                                      'source_row': 1000 + np.arange(24)},
                                     index=[f'cell_{i}' for i in range(24)]),
                    var=pd.DataFrame(index=[f'g{i}' for i in range(8)]))
    obj.obs.loc[['cell_1', 'cell_3', 'cell_8'], 'missing'] = 0
    obj.layers['log'] = np.log1p(expression)
    obj.obsm['spatial'] = random.normal(size=(24, 2))
    prior = load_prior()
    _, ref, model, info = compute_compact_covet(obj, prior, k_spatial=6, covet_gene_num=8)
    return ref, model, info, prior


def test_saved_original_ids_dense_access_and_independent_distance(tmp_path):
    ref, model, info, prior = reference()
    groups = certificate_from_reference(ref, prior, info)
    save_reference(tmp_path / 'reference', model, ref, info, zero_groups=groups)
    restored = StoredReference(tmp_path / 'reference')
    assert isinstance(restored.model.factors, np.memmap)
    np.testing.assert_array_equal(restored.model.factors, model.factors)
    np.testing.assert_array_equal(restored.model.mean, model.mean)
    np.testing.assert_array_equal(restored.contract['gene_names'], np.asarray(ref.var_names))
    np.testing.assert_array_equal(restored.contract['spatial_neighbors'], info['spatial_neighbors'])
    local = np.array([4, 0, 10, 2])
    original = np.asarray(info['ref_indices'])[local]
    np.testing.assert_array_equal(restored.local_ids(original), local)
    x = np.asarray(ref.layers['log'])
    centered = x[info['spatial_neighbors'][local]] - x.mean(axis=0)
    covariances = np.swapaxes(centered, 1, 2) @ centered / 5
    covariances += model.alpha * np.eye(x.shape[1])
    expected_roots = []
    for covariance in covariances:
        values, vectors = eigh(covariance)
        expected_roots.append((vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T)
    expected_roots = np.asarray(expected_roots)
    np.testing.assert_allclose(restored.covariances(original), covariances, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(restored.roots(original), expected_roots, rtol=1e-9, atol=1e-10)
    pairs = np.array([[original[0], original[1]], [original[2], original[3]], [original[1], original[1]]])
    expected_distances = np.array([np.sum((expected_roots[0] - expected_roots[1])**2),
                                   np.sum((expected_roots[2] - expected_roots[3])**2), 0.])
    np.testing.assert_allclose(restored.distances(pairs), expected_distances, rtol=1e-9, atol=1e-10)
    with pytest.raises(ValueError, match='not in the observed reference'):
        restored.roots([1])
    with pytest.raises(IndexError, match='out of range'):
        restored.roots([-1])
    with pytest.raises(IndexError, match='out of range'):
        restored.roots([1000])  # Source rows do not index the original AnnData input.


def test_model_load_rejects_inconsistent_metadata(tmp_path):
    _, model, _, _ = reference()
    model.save(tmp_path / 'model')
    file = tmp_path / 'model/metadata.json'
    metadata = json.loads(file.read_text())
    metadata['shape'][0] += 1
    file.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='Inconsistent stored representation'):
        CompactCovet.load(tmp_path / 'model')
