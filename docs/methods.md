# How the compact representation works

COVET describes a cell's spatial neighborhood with a covariance matrix. This implementation stores factors for its principal square root and uses those factors to calculate the existing squared Frobenius distance. It does not fit a biological rank cutoff or change the metric.

For expression `X` with shape `(N, G)`, let `mu` be the mean over the selected reference cells. Each cell has `k` spatial neighbors, excluding itself. With `z_r = X[r] - mu`, the covariance is

```text
C_i = sum(z_r z_r.T for r in neighbors_i) / (k - 1) + alpha I
alpha = 1e-5 * mean(all entries of all unregularized C_i)
```

The ridge includes off-diagonal entries. It is not the mean diagonal or a separate ridge per cell. The mean and ridge are calculated from the same selected reference used by the dense comparator, before processing output chunks. Neighborhoods and batch fallback follow the pinned PRISM selection rules, with the current adapter correcting the boundary where a batch has exactly k cells: it needs k+1 cells to provide k non-self neighbors. The bundled prior and historical experiment records retain their original behavior.

Write the centered, scaled neighborhood as `A_i`, with shape `(k, G)`. The code constructs `B_i`, with shape `(G, min(k, G))`, such that

```text
sqrt(C_i) = sqrt(alpha) I + B_i B_i.T
d(i, j) = ||B_i B_i.T - B_j B_j.T||_F^2
```

The common identity term cancels in distances. A small Gram eigendecomposition usually supplies the factors; thin SVD handles the existing numerical rank-deficiency condition. No positive mode is deliberately discarded. Floating-point reconstructions still have errors, so the numerical checks remain part of the contract.

Distances use factor norms and cross-products. Near cancellation, the existing code recomputes a pair in the combined column space with float64 QR. That fallback stabilizes subtraction; it does not certify that two covariances are equal. The [optional zero policy](numerical_contract.md) handles a narrower equality case separately.

The PRISM adapter searches every candidate. It processes query and database chunks, excludes self by ID, and retains the requested nearest edges. Search remains quadratic in the number of reference cells. Compact factor storage is proportional to `N * G * min(k, G)`; dense root storage is proportional to `N * G * G`. Larger neighborhoods reduce this advantage and can increase runtime and memory.

The adapter returns the reference AnnData object, the model, and explicit cell/gene/neighborhood mappings. It leaves dense covariance and root arrays out of the primary compact path. `model.roots(indices)` and `model.covariances(indices)` reconstruct requested reference-local rows. Saved-factor access uses original input IDs through `StoredReference`; see the [index conventions](numerical_contract.md#index-spaces).

The MERFISH/Xenium graph workers prepare `log1p(float64(X))` once, with no count normalization or HVG refit. This is an experiment choice, not an automatic transform in the PRISM adapter. An existing supplied HVG mask can override a requested gene count in PRISM, so the workers slice the frozen gene panel first and then request all its genes. New callers should prepare the intended float64 expression layer explicitly. Paired S1 training uses its separately documented released HVG/normalization procedure.

The original graph study ends at released sparse neighbor selection. The later [paired S1 workflow](FULL_PRISM_20261111.md) also completes PRISM training, checkpoint reload, protein imputation and embedding evaluation. Its single-section result does not establish accuracy across datasets. See the [results](results.md), [input preparation](data.md), and [numerical contract](numerical_contract.md).
