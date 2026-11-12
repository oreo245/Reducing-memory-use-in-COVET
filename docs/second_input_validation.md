# Second complete-input validation

This report summarizes the historical October phase. Each completed second-input method has one fresh-process run; scaling comparisons have three repetitions. The new original-section CPU check is separate: [REAL_DATA_REPRODUCTION.md](REAL_DATA_REPRODUCTION.md).

The [November CUDA extension](CUDA_XENIUM_20261111.md) separately records fresh
whole-Xenium replays, the CPU retry and the complete 243-gene bounded-dense,
compact and automatic tests. The original interrupted attempt and resource
exclusion below remain historical records.

## Input scopes

| Input | Retained scope |
|---|---|
| Preferred Xenium | All 74,132 cells in the supplied coordinate object, with the first 64 source-ordered genes of 243. There are no valid section/specimen identifiers. `single_source_scope` is an extraction placeholder. This is a complete object, not an identified tissue section or full-panel validation. |
| Declared MERFISH fallback | All 5,235 source rows of `mouse2_slice99`, with `sample_id=dataset2_sample5`, matching slice annotation, 113 FOVs and all 254 genes. This is a complete section from the same MERFISH source as earlier integration. |

Xenium expression is finite nonnegative integer-valued float32, observed range 0–93. MERFISH expression is processed nonnegative fractional float64, not claimed to be raw counts. Neither input has coordinate units in the inspected annotations. The [manifests](../data/provenance/) preserve source/selection identities; [data documentation](data.md) distinguishes full-file from extracted-array checksums.

All methods use one `log1p(float64(X))`, no normalization or HVG refit, spatial `k=6`, graph `k_env=30`, consumer `k_top=5`, the selected-reference global mean and the shared all-entry ridge. Source cells remain observed; the frozen target-observed mask is separate. Source rows, input IDs, reference positions and consumer-local positions remain distinct.

## Completion and stop record

Five of six preferred Xenium workers completed: packed Torch CPU/CUDA, packed sklearn CPU, factor64 CUDA and factor32 CUDA. Their directed graphs have shape `(74132,74132)` and 2,223,960 stored entries. Stored zeros count as entries but disappear from usable sparse-consumer candidates.

The factor64 CPU attempt exited under the time guard after host suspension. Its process wall interval was **4,896.403 s**, system-awake interval **1,333.692 s**, and estimated suspension **3,562.711 s**. Its timing-validity flag is false, and it left no completed numerical artifacts. This does not establish that active computation exceeded 30 minutes. Awake elapsed is not CPU execution time or a completed benchmark. The missing sixth method is explicit in the planned-scope audit.

That incomplete guarded attempt triggered the predeclared MERFISH fallback. All eight fallback workers completed: packed Torch CPU/CUDA, packed sklearn CPU, factor64 CPU/CUDA, factor32 CPU/CUDA and native-full CUDA. Their graphs have 157,050 stored entries. The fallback was not a replacement chosen after discovering Xenium's unfavorable compatibility result.

Whole Xenium G243 native execution was resource-limited/not run. One float64 covariance array alone requires 35,019,363,744 bytes, or 32.614 GiB, exceeding the 20 GiB host budget before workspace/root allocation.

## Numerical and downstream checks

The independent audits recompute input statistics and spatial neighbors, construct SciPy `gesvd` float64 roots, check the frozen sampled roots and 2,048 pairs, and check all union-edge weights. They evaluate disputed cutoffs without changing tolerances. Explicit mappings, graph serialization, neighbor metadata, released-consumer replay and available factor sidecar access are checked separately.

| Completed Xenium method | Original differing consumer rows | Shared-policy differing rows | Numerical graph gate | Exact shared qualification |
|---|---:|---:|---|---|
| Factor64 CUDA vs packed CUDA | 5 | 3 | Pass | Fails |
| Factor32 CUDA vs packed CUDA | 6 | 4 | Pass | Fails |
| Packed Torch CPU vs packed sklearn CPU | 5 | 1 | Pass | Fails |
| Packed CUDA reference | 0 | 0 | Pass | Pass |
| Packed sklearn CPU reference | 0 | 0 | Pass | Pass |

The five completed Xenium methods agree on reference/gene/spatial-neighbor identities and mean/ridge at the locked bounds. The largest factor64 sampled-root relative error is `4.225e-13`; its largest fixed-pair error/bound ratio is `1.902e-5`. The maximum stored-graph ratio across methods is `0.07496`, below 1. There are no meaningful beyond-bound cutoff substitutions.

Under the shared rule, factor64 CUDA queries **19234, 66856 and 68802** contain the same five selected IDs in a different order. Factor32 CUDA additionally changes membership at query **36216**. Packed Torch CPU differs from sklearn in membership at query **27150**. Original factor64 zero-sensitive queries **7788 and 8067** stop differing under the certificate. IDs here are positions in the prepared whole Xenium input; source/cell identities remain in the discrepancy records. The exact ordered gate was not relaxed to accept the three order changes.

The 248 original Xenium discrepancy observations include 164 graph-support tie observations and 84 consumer observations across policies/methods. Reporting refinements identify the consumer records as 36 unchanged-context, 24 rank-order tie, eight cutoff-tie membership and 16 original-policy zero-edge records. These are observations, not unique affected-cell counts. Refinements preserve the original classifications and do not alter numerical values or qualification.

**All eight MERFISH methods pass under both policies and exactly match their selected same-device baseline's ordered consumer selections.** The largest factor64 root relative error is `3.307e-15`; its fixed-pair ratio is at most `1.272e-6`. The maximum stored-graph ratio is `0.12179`, below 1, with no meaningful beyond-bound cutoff substitutions. Mean differences are zero; maximum ridge difference is `5.294e-23`. Its 16 recorded graph-support observations concern two distance-equivalent boundary queries. There are no consumer differences and no stored zero edges.

These consumer checks are within device: packed sklearn on CPU where present, packed Torch on CUDA. They do not assert CPU/CUDA identity or graph bitwise identity. See [compatibility rows](../results/second_input_compatibility.csv), [discrepancies](../results/discrepancies.csv) and [audit records](../results/evidence/).

## Single-run costs

These are adjusted complete-primary-process seconds and observed host peaks including diagnostics. They are not three-repeat speedup estimates. Torch peaks below refer to primary allocation/reservation, not exact whole-device attribution.

| Xenium G64 method | Adjusted seconds | Host working set / private GiB | Torch allocated / reserved MiB |
|---|---:|---:|---:|
| Packed Torch CPU | 261.54 | 6.397 / 6.957 | — |
| Packed sklearn CPU | 235.64 | 6.393 / 6.956 | — |
| Packed Torch CUDA | 60.04 | 6.507 / 7.259 | 1176.7 / 1182.0 |
| Factor64 CUDA | 222.98 | 1.896 / 3.015 | 266.8 / 286.0 |
| Factor32 CUDA | 129.48 | 1.812 / 2.793 | 137.1 / 144.0 |
| Factor64 CPU | Incomplete; invalid timing | — | — |

Whole Xenium compact CUDA uses less observed memory but is slower and fails the exact ordered-consumer gate. No complete factor64 CPU comparison exists.

| MERFISH G254 method | Adjusted seconds | Host working set / private GiB | Torch allocated / reserved MiB |
|---|---:|---:|---:|
| Packed Torch CPU | 37.17 | 7.029 / 7.590 | — |
| Packed sklearn CPU | 41.75 | 7.028 / 7.590 | — |
| Factor64 CPU | 15.89 | 0.819 / 1.369 | — |
| Factor32 CPU | 12.99 | 0.762 / 1.318 | — |
| Packed Torch CUDA | 30.60 | 7.141 / 7.891 | 1293.5 / 1298.0 |
| Native full CUDA | 29.07 | 7.142 / 7.892 | 2576.8 / 2582.0 |
| Factor64 CUDA | 8.64 | 1.397 / 2.409 | 126.2 / 134.0 |
| Factor32 CUDA | 7.46 | 1.363 / 2.354 | 67.1 / 78.0 |

MERFISH shows lower compact elapsed time and observed peaks at this configuration, including the faster measured native-full CUDA control. Native/factor64 uses different search precision; native Torch/factor32 matches only nominal representation/search precision with its existing QR fallback. Sklearn accumulation is library-dependent. Exact field meanings are in the [data dictionary](result_data_dictionary.md).

The supported conclusion is another complete within-source MERFISH workflow. Whole Xenium supplies complete-object numerical evidence with retained tie/order limitations and an incomplete CPU method. It is not an unqualified independent-platform or full-G243 validation.
