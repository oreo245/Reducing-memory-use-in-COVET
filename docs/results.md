# Results and limits

These tables report the completed 5 October 2026 phase. Their numerical values and qualification rules are preserved. The new complete MERFISH CPU check is reported separately in [REAL_DATA_REPRODUCTION.md](REAL_DATA_REPRODUCTION.md); it does not replace these tables or rerun the scaling grid.

November results are separate: [fresh CUDA installation](FRESH_CUDA_20261111.md),
[automatic selection and complete Xenium runs](CUDA_XENIUM_20261111.md), and
[full released PRISM training and held-out protein evaluation](FULL_PRISM_20261111.md).
The new selector's directly measured pipeline intervals differ from the
historical adjusted complete-process times below.

A second complete MERFISH section passed the tested numerical and same-device ordered-consumer contract. All 201 scaling workers completed with valid timings. Their 402 original/shared-policy numerical checks passed; 44 of 54 paired performance comparisons also passed the exact shared-policy consumer gate. Of those 44, 39 were faster with compact factors and five were slower.

## Complete-input checks

All 5,235 cells, 254 genes and 113 FOVs of MERFISH `mouse2_slice99` were retained. All eight measured methods agreed with their selected same-device baseline's ordered consumer outputs under both policies. Sixteen recorded graph-support observations were distance-equivalent cutoff ties and did not change those selections. This is another complete section from the same source as the earlier integration, so it establishes within-source portability.

Whole Xenium retained all 74,132 supplied cells and the first 64 source-ordered genes of 243. Five methods completed and passed numerical graph checks. Factor64 CUDA still had three order-only consumer differences after the shared policy. Factor32 CUDA also had one membership difference; packed Torch CPU had one membership difference against packed sklearn CPU. These do not qualify as exact ordered-output agreement. One factor64 CPU attempt was interrupted after host suspension and supplied neither valid completed timing nor numerical artifacts. The full G243 native comparison was not run because its covariance array alone exceeded the host budget.

See [the second-input report](second_input_validation.md) for exact scopes, numerical bounds, differing query IDs and single-run cost observations. These checks do not establish universal compatibility, cross-device identity, or independent-platform success.

## Scaling comparisons

The ten deterministic Xenium configurations vary `N=512–8192`, `G=64/128/243`, and spatial `k=6/12/24/48`. Cell subsets are nested and sorted back to source order; gene panels are source prefixes, not refitted HVGs. Statistics and spatial neighbors are recomputed within each selected input. Each feasible primary comparison has three interleaved fresh-process repetitions. Multiple comparisons share runs, so 54 comparisons are not 54 independent configurations.

The following ratios use median adjusted complete-primary-process time, baseline divided by compact. A ratio above 1 favors compact. Every baseline, slower case and nonqualifying comparison remains in the [54-row summary](../results/scaling_summary.csv).

| Regime | Recorded finding | Qualification |
|---|---|---|
| N2048, G243, k6, CPU | Packed sklearn 15.877 s; factor32 6.637 s, **2.392×**; factor64 6.847 s, **2.319×**. | Sklearn is the qualified CPU baseline. Faster measured Torch alternatives differ in consumer membership. |
| N2048, G243, k6, CUDA | Native-full 13.825 s; factor64 6.344 s, **2.179×**. Packed/factor64 is 2.252×. | Factor32 CUDA differs in consumer membership and has no qualified ratio. |
| N2048, G64, k6 | Against native-full, CPU factor32/factor64 ratios are **1.048× / 1.018×**; CUDA **1.050× / 1.042×**. | Complete-cost gains are small. Compact CUDA host working set/private commitment is higher despite lower Torch allocation. |
| N4096, G128, k6 | Packed CPU/factor32/factor64 ratios **1.401× / 1.277×**; packed CUDA **1.627× / 1.555×**. | All pairs qualify, with lower observed host peaks. |
| N2048, G128, k24, CPU | Packed 8.243 s; factor32 10.409 s, **0.792×**; factor64 14.738 s, **0.559×**. | Both compact paths are slower despite lower host peaks. |
| N2048, G128, k48, CPU | Packed 8.449 s; factor32 28.080 s, **0.301×**; factor64 40.315 s, **0.210×**. | Factor64 also has higher host peaks and more logical representation bytes. |
| N2048, G128, k48, CUDA | Factor32 **1.175×**, factor64 **0.735×** against packed. | Both have higher private commitment and primary Torch allocation; factor64 is slower. |
| N8192, G128, k6 | All four factor/device comparisons have raw timings but no qualified speedup. | One query retains the same five IDs in a different order in every repetition. |

The strongest benefits occur with a larger gene panel and a small neighborhood. Other regimes can be slower or use more memory. Among the 39 qualified faster comparisons, 16 reduced complete time by at most 10% and 23 by more than 10%. That bin is descriptive; three computational repeats are not biological replication or a significance test.

## Measurement and precision

Adjusted complete-primary-process time is guard wall time minus measured diagnostic extras. It retains interpreter startup/report/exit and polling residual. It is a subtraction-based estimate of the stated task boundary, **not a directly measured diagnostics-free process**. The required primary task pays construction, search, the shared rule, released consumer selection, and graph/index metadata output. The tables separately retain worker-primary, compute-only and unadjusted full-process times.

Host working-set/private peaks cover the full guarded worker, including diagnostic original-policy work, bounded validation and optional sidecars. They are not primary-only memory measurements. Torch allocated/reserved peaks and NVML whole-device observations have different meanings; neither replaces host peaks or exact per-worker WDDM allocation.

Native/factor64 comparisons use different search precision. Native Torch/factor32 comparisons match nominal float32 representation/search precision while retaining the compact float64 QR fallback. Sklearn accumulation is library-dependent. The summary records these classes rather than treating a float32 output graph as matched arithmetic. See the [dictionary](result_data_dictionary.md) before making figures or speedup claims.

## Files to use

| File | Purpose |
|---|---|
| [scaling_runs.csv](../results/scaling_runs.csv) | All 201 measured workers, timings, memory, precision and compatibility fields. |
| [scaling_summary.csv](../results/scaling_summary.csv) | All 54 three-repeat baseline/factor comparisons, including ten that fail qualification. |
| [second_input_runs.csv](../results/second_input_runs.csv) | Fourteen planned complete-input/fallback attempts, including the interrupted worker. |
| [second_input_compatibility.csv](../results/second_input_compatibility.csv) | Original/shared findings, incomplete attempt and resource exclusion. |
| [discrepancies.csv](../results/discrepancies.csv) | Graph/consumer observations with original and refined classifications. |
| [supporting audit records](../results/evidence/) | Input, scope, numerical, timing and reporting records retained to trace the tables. |
| [archived plans and amendments](evidence/README.md) | Byte-identical historical text; current commands are in [reproduction](reproduction.md). |

The historical study tested the graph and released non-training consumer boundary.
These software measurements do not establish biological prediction accuracy,
neural-training gains, a new COVET metric, or a universal drop-in replacement.
The subsequent paired-data training report supplies a distinct, explicitly
limited held-out prediction evaluation.
