# Numerical and sparse-neighbor contract

The adapter targets PRISM commit `bb68591a58f455d0b8be49be6feb94a5633fa24b`. The bundled [prior module](../src/covet_compact/_vendor/prism/prior.py) is unchanged. The optional policy is named `certified_identical_centered_outer_terms_v1`. Original and amended comparisons remain separate.

## Shared input and precision

Each compared path must use the same reference cells, gene order, float64 prepared expression, spatial neighbors, selected-reference global mean, `k - 1` divisor, and common ridge. The ridge is `1e-5` times the mean of **all** unregularized covariance entries, including off-diagonals. Chunking must not substitute chunk-specific means or ridges.

The original scaling benchmark and released-path replays construct factors in CPU float64 arithmetic. Factors are stored and searched as float64 or float32. Native roots, native search features, and all saved graph weights are float32. The newer [automatic-selector comparisons](CUDA_XENIUM_20261111.md) construct both compact and independently bounded dense representations in CUDA float64, then store and search them as float32. These construction and timing boundaries remain separate. A native Torch/factor32 comparison matches nominal representation/search precision, with the compact float64 QR fallback retained. Native/factor64 comparisons use different search precision. Sklearn's internal accumulation is library-dependent. A float32 saved graph does not establish matched search arithmetic.

The fitting APIs accept only float32 or float64 factor storage. Integer and
other unsupported storage dtypes are rejected before factor construction.

For an independent squared root distance `d`, and `E` equal to the sum of the two independent root squared norms, the frozen pair error bounds are:

```text
float64: 1e-10 * max(E, 1) + 1e-8 * abs(d)
float32: 2e-5  * max(E, 1) + 2e-4 * abs(d)
```

Primary factor64 sampled-root relative error is bounded by `1e-8`. Mean/ridge checks use `rtol=1e-12, atol=1e-14`. Fixed factor64 pairs use the float64 bound; saved edge weights use the float32 bound even after float64 search. Cutoff and matched-edge checks combine the relevant bounds. These bounds define the checks; they do not imply bitwise equality. The archived protocols retain the original rules and dated amendments.

## Index spaces

| Name | Meaning |
|---|---|
| Source row / cell name | Position or label in the acquired dataset. Retained separately for traceability. |
| Original input ID | Row position in the AnnData input to the adapter. For a scaling subset, this is a subset position, not an original dataset row. |
| Reference-local ID | Row position after removing source-missing cells. Factors and spatial-neighbor arrays use this space. |
| Target-observed local ID | Position in the supplied target `observed_ids` list. This is what the sparse consumer returns. |

`ref_indices` maps reference-local IDs to original input IDs. Graph remapping produces an original-input-sized CSR graph; source-missing cells retain absent rows/edges. Recover global consumer selections with `observed_ids[local_indices]`. Source missingness and the target-observed mask have different roles. `StoredReference` maps requested original input IDs to factors and rejects cells absent from the observed reference. Gene names preserve the common basis and order.

The current compact adapter and selector require at least three source-observed reference cells and cap spatial `k` at `n_reference - 1`. A spatial batch needs strictly more than `k` cells to exclude self. Both APIs apply the configured global fallback when a batch has exactly `k` cells, and raise a clear error if fallback is disabled. This corrects an upstream boundary check without changing the bundled prior or historical experiment receipts. References and batches in the measured studies exceed these boundaries, so their calculations are unaffected. Querying empty source-missing graph rows can still fail the consumer's required-neighbor count. Callers must choose a supported reference/query scope rather than silently dropping those failures.

## Stored edges and the released consumer

The default graph builders produce directed graphs with selected float32 weights, including explicit zeros. The optional row-refinement path described below retains float64 corrected weights. Self is excluded by cell identity, not by a zero-distance test. SciPy save/load preserves CSR entries; saving a graph does not itself implement PRISM's consumer filtering.

The released sparse `prepare_similarity_subset` copies the graph and removes zeros. It then filters to target-observed IDs, excludes self and nonfinite values, stably sorts by ascending distance, and returns local observed-list indices. Every query needs at least `k_top` usable candidates or the call raises `ValueError`.

| Stored situation | Sparse-consumer behavior |
|---|---|
| Absent edge | Not a candidate. |
| Explicit `+0.0` or `-0.0` | Removed before selection. |
| Tiny finite positive distance | Eligible; there is no consumer epsilon threshold. |
| Self-edge | Excluded by identity. |
| Nonfinite edge | Excluded. |
| Too few usable neighbors | Raises; no refill or silent reduction of `k_top`. |

Graph builders ordinarily save nonnegative distances. The consumer alone is not a general distance validator: a manually supplied finite negative nonzero weight can survive its filtering. The dense consumer follows different zero and failure rules; converting a sparse graph to dense also turns absent entries into zeros and is not an equivalent workaround.

Sparse symmetrization uses numeric `maximum` or averaging. A one-way positive edge retains its weight under max and is halved under average; zero structure can disappear. Neither operation repairs zero-sensitive neighbor selection. The tested primary comparisons are directed.

## Optional equality policy

`certified_groups` computes float64 centered neighborhood rows, canonicalizes each whole row's sign and signed zero, sorts the full row byte strings, and keeps multiplicities. Identical signatures identify the same represented multiset of outer products. Python compares the complete byte keys; a hash collision alone does not establish equality.

For a common gene basis, mean, neighborhood size/divisor and ridge, that condition is sufficient for equal mathematical covariances. The policy replaces weights with exact zero only on **already stored** edges whose endpoints have the same group. It preserves support and all uncertified weights, updates neighbor metadata, and calls the unchanged consumer. Apply it to both paths for a shared-policy comparison, before symmetrization.

The policy adds no absent pairs, epsilon weights, or replacement candidates. It does not change spatial neighbors, target-observed IDs, `k_env`, or `k_top`. Duplicate-only inputs can still fail after all usable edges disappear. Reapplying the policy to an amended directed graph is idempotent.

The certificate is sufficient, not necessary. For example, centered scalar rows `[1,1,1,1]` and `[2,0,0,0]` have equal sums of outer products but different signatures. Failure to certify does not prove unequal covariance. The policy also does not solve near-equality, every algebraic equality, positive-distance ties, or float32 underflow. Its recomputation helper is scoped to the tested expression/layer route; certified `use_obsm` behavior is not established.

Saved sidecars retain the group labels and policy. `StoredReference.distances` applies certified zeros to requested original-ID pairs, even when a pair is absent from the graph. Bare `model.distances` remains the original numerical calculation. Reconstructed roots/covariances are not forced to become bitwise equal.

## Ties and qualification

The sparse consumer uses stable mergesort. For an unchanged CSR representation, tied distances preserve stored candidate order. It installs no independent cell-ID tie rule for arbitrary unsorted CSR. Torch top-k, sklearn graph lookup, and spatial-neighbor lookup also have no project-wide lexicographic tie guarantee. Backend, chunking, precision or library changes can affect a cutoff or order.

Numerical graph compatibility and exact downstream compatibility are different checks. The frozen equivalent-output gate requires the same actual **ordered** consumer selections against a same-device released baseline, along with input, root/pair/graph and persistence checks. CPU uses packed sklearn where measured; CUDA uses packed Torch. The checks do not assert cross-device identity. Distance-equivalent substitutions may pass numerical checks while still failing the strict consumer gate. Whole Xenium and some scaling configurations retain such failures in the [results](results.md).

## Optional independent row refinement

`covet_compact.refinement.refine_neighbor_rows` uses original prepared float64
expression and frozen reference statistics to reconstruct independent SciPy
thin-SVD roots and rescan every candidate for requested rows. Exact certified
covariance classes use their lowest-ID representative for both zero and
positive equal-distance decisions. Candidates are ordered by raw float64
squared distance, then reference-local ID, with the original stored degree.
No tolerance buckets or distance jitter are used. Corrected weights remain
float64; untouched numeric values and CSR entry order are preserved.

This is an explicit CPU postprocess with added work and a planned-array memory
guard. It leaves the default builders and historical receipts intact. The
released sparse consumer still drops zero edges, with no refill. Agreement
after applying one shared oracle correction does not independently prove the
original backends' floating-point arithmetic equivalent. Full-candidate scans
cover selected rows; unrequested rows retain their original numerical behavior.
See [the precision/refinement guide](AGREEMENT_AND_PRECISION.md).
