# Fresh CUDA, Xenium and backend-selection experiments

These November experiments use the [fresh CUDA installation](FRESH_CUDA_20261111.md)
and new external output directories. The October study and frozen configurations
are preserved. Full paired-modality PRISM training is a separate experiment in
[FULL_PRISM_20261111.md](FULL_PRISM_20261111.md).

## Completed selector experiments

All **33 CUDA selector workers** completed with valid guarded timings, sampled
numerical checks and exact graph/consumer round trips: 27 repeated small-input
runs and six complete-input runs. The
[run records](../results/selection_20261111/runs.json) and
[actual-output comparisons](../results/selection_20261111/comparisons.csv)
keep timings, choices, memory, graph support and consumer agreement separate.

| N=2,048 regime | Dense median | Compact median | Automatic median | Automatic choice |
|:--|--:|--:|--:|:--|
| G243, k6 | 12.365 s | 0.807 s | 2.912 s | Compact, 3/3 |
| G128, k48 | 12.600 s | 6.060 s | 8.750 s | Compact, 3/3 |
| G64, k96 | 6.375 s | 29.306 s | 12.648 s | Dense, 3/3 |

Every small-input run agreed exactly with its bounded dense control on ordered
consumer outputs. Automatic mode picked the faster measured fixed backend in
**9/9 repeated trials**, but its pilot cost made it slower than that fixed
backend. In the k96 case, automatic selection still improved on blindly choosing
compact. These are computational repeats on three regimes, not independent
biological replications or a guarantee about unmeasured inputs.

All complete-input rows below retain **74,132 cells**, spatial k6 and either the
first 64 genes or **all 243 supplied genes**. Costs are descriptive single runs:

| Panel | Dense pipeline | Compact pipeline | Automatic pipeline | Automatic choice |
|:--|--:|--:|--:|:--|
| G64 | 283.266 s | 111.534 s | 112.858 s | Compact |
| G243 | 639.070 s | 133.286 s | 130.764 s | Compact |

Automatic mode also selected the faster fixed backend in both complete-input
cases. Pilot time was 1.306 s at G64 and 2.136 s at G243. The automatic G243 run
was slightly faster overall than the fixed compact run despite paying for its
pilot; these separate single runs do not imply a negative pilot cost.

Peak primary Torch allocation at G243 was **8.21 GiB dense** versus **0.44 GiB
compact/automatic**. These allocator counters include graph/consumer execution
and exclude driver/context and unrelated applications. Host peaks include
loading and validation, as defined below.

Numerical agreement does **not** imply exact whole-input neighbor agreement.
Compact and automatic have these actual differences from their bounded dense
control; membership differences are a subset of ordered-row differences:

| Panel | Support symmetric difference | Ordered consumer rows differing | Membership rows differing | Maximum matched-edge weight difference |
|:--|--:|--:|--:|--:|
| G64, compact or auto | 12 | 1 | 1 | 0.0000572205 |
| G243, compact or auto | 12 | 4 | 1 | 0.0002899170 |

Automatic consumer outputs agree exactly with the fixed compact outputs on both
panels. The sampled oracle does not classify the new complete-panel substitutions
as proven cutoff ties, and G243 has no exhaustive root/cutoff audit. These runs
do not establish exact backend interchangeability or a compatibility-qualified
speedup. The ordered and membership differences remain in the comparison CSV.

![CUDA selector timings, three fresh repetitions per mode with individual points and consumer checks](assets/cuda-selector-validation.svg)

![Complete Xenium single-run time and peak Torch allocation at both gene panels](assets/cuda-whole-xenium-validation.svg)

Figures are also available as [selector PNG](assets/cuda-selector-validation.png),
[selector PDF](assets/cuda-selector-validation.pdf),
[whole-input PNG](assets/cuda-whole-xenium-validation.png) and
[whole-input PDF](assets/cuda-whole-xenium-validation.pdf).
The [figure-data record](assets/cuda-validation-figure-data.json) retains source
checksums, individual measurements and eligibility decisions.

## Released-path replays and completed CPU retry

All **five released-path workers** completed with valid timings and passed
independent numerical checks under both original and certified policies
(**10 policy rows**). The audit reconstructed **74,132 independent thin-SVD
roots**, checked **2,223,983 retained union edges**, and scanned exact cutoffs
for **23 disputed graph queries**. This audit covers the released G64 workers;
the new selector workers have the separately declared sampled checks.

| Released method | Device | Adjusted primary process | Shared-policy ordered consumer rows differing |
|:--|:--|--:|--:|
| Packed reference | CUDA | 43.424 s | 0 |
| Compact float64 | CUDA | 214.321 s | 3 |
| Compact float32 | CUDA | 137.682 s | 4 |
| Packed sklearn reference | CPU | 142.651 s | 0 |
| Compact float64 retry | CPU | 715.744 s | 0 |

The CPU float64 retry agrees exactly with its CPU baseline across all cells,
including saved graph/consumer replay. It is slower: the qualified descriptive
baseline/method ratio is **0.1993**. Its historical suspended attempt remains
preserved separately. CUDA float64 has three order-only differences (query IDs
19234, 66856, 68802); CUDA float32 also changes membership at query 36216.
The independent audit finds no meaningful graph-cutoff substitutions under its
locked numerical bounds, but these CUDA methods fail exact consumer agreement
and receive no compatibility-qualified timing ratio.

The released packed CUDA reference is faster than either released compact
replay at G64. It constructs on the CPU and searches on CUDA. The automatic
selector profiles the two new CUDA-construction implementations, so its
successful choices do not establish the fastest method across these different
candidate sets and timing boundaries.

The [replay records](../results/cuda_replay_20261111/released_replay.json),
[cost table](../results/cuda_replay_20261111/released_replay.csv),
[independent compatibility checks](../results/cuda_replay_20261111/released_compatibility.csv)
and [discrepancy details](../results/cuda_replay_20261111/released_discrepancies.csv)
retain all outcomes. This extension contains **38 completed graph workers**
(33 selector plus five released-path replays); it does not replace the original
201-worker scaling study.

## Declared scopes

| Experiment | Data and methods | Repetitions |
|:--|:--|:--|
| Released CUDA replay | All 74,132 Xenium cells, first 64 genes, spatial k=6; released packed reference and existing compact float32/float64 adapter. | One fresh process per method. |
| Previously interrupted CPU method | The same complete G64 input, packed-sklearn CPU reference and existing compact float64 adapter. | One new guarded run per method, preserving the interrupted historical attempt. |
| Selector comparisons | Frozen N2048/G243/k6 and N2048/G128/k48 Xenium configurations; independent bounded dense, compact and automatic modes on CUDA. | Three fresh processes per mode/configuration, with rotated mode order. |
| Neighborhood stress case | Frozen N2048/G64 cells/genes, explicitly overridden spatial k=96; same three CUDA modes. | Three fresh processes per mode. This is a new scope outside the archived grid. |
| Complete panels | All 74,132 cells at G64 and the complete G243 panel, spatial k=6; same three CUDA modes. | One fresh process per mode/panel; costs are descriptive single runs. |

No cell crop or fitted gene selection is substituted for either complete input.
Prepared Xenium expression and metadata arrays are checked against the archived
boundary before use. New workers apply one `log1p(float64(X))`, retaining source
order and the declared source-prefix panel. The target-observed mask restricts
consumer donors, not the reference cells used for covariance statistics.

The bounded dense backend independently forms covariance matrices, computes
matrix roots, and packs the weighted upper triangle in construction chunks.
It avoids the original full-panel native allocator's 35,019,363,744-byte
float64 covariance array. This is a complete-panel mathematical baseline with
different allocation/construction behavior; it is not evidence that the
unmodified native allocation fits the historical host budget.

## Controls and measurements

- New selector comparisons use float64 construction on CUDA and explicitly
  stored/searched float32 representations; retained graph weights are float32.
  Existing released-adapter replays retain their historical CPU-construction
  boundary. Results from these boundaries are kept separate.
- All selector modes use the same reference, genes, spatial neighborhoods,
  query/database chunks, shared zero policy and released consumer. Certified
  zeros are applied after candidate retention, with no refill or forced tie
  ordering. The automatic pilot changes no reference statistics.
- Input identities cover expression, cell/gene names, coordinates, batches and
  target-observed IDs. Comparison contexts include algorithm source hash,
  libraries, precision, chunks, candidate count and policy.
- Guards request idle-sleep prevention without changing power settings. Each
  worker has a two-hour limit, 20 GiB working-set and 24 GiB private-commitment
  caps. CUDA workers cap the Torch allocator at 10 GiB. Whole-device NVML and
  Torch allocation/reservation have separate meanings.
- Guard receipts retain exit status, memory, elapsed time and suspension
  detection. Failed, capped or suspend-invalid runs do not supply timing ratios.
  Completed numerical artifacts remain visible independently of timing validity.

The new `pipeline_seconds` sums graph construction/selection and actual released
consumer execution. Automatic pilot overhead is included. Input loading,
serialization and sampled validation are reported separately. Full-process
wall time and host peaks include these diagnostics. These times differ from
the October subtraction-based adjusted complete-process measurement.

## Numerical and selection checks

Each new selector worker checks full-reference mean and ridge against a separate
row-sum calculation, then independently constructs thin-SVD roots for the frozen
sampled root IDs, the first 128 frozen pairs, and 256 sampled retained edges.
Float64 roots use a relative-error gate of `1e-8`; float32 representation roots
use `1e-5`. Pair and saved-edge bounds follow the existing
[numerical contract](numerical_contract.md). These bounded samples do not replace
an exhaustive full-input root or disputed-cutoff oracle.

Actual graph support, matched-edge weights and ordered/member-wise consumer
outputs are compared separately. Sparse round trips and replayed consumer
outputs are checked. Consumer failures preserve their completed graphs and
explicit errors.

Automatic decisions are compared with both eligible fixed modes from the same
configuration, input identity, context and repetition. Reported regret includes
the pilot cost; a fastest-backend claim requires valid runs of both fixed modes.
Choosing the faster backend does not establish identical neighbors or improved
biological predictions. See [the selector guide](AUTOMATIC_SELECTION.md).

## Reproduction

Use the fresh environment's Python. Initialize and prepare a new workspace:

```text
python scripts/setup_workspace.py --workspace ../Project/cuda-extension-replay
python scripts/prepare_inputs.py --workspace ../Project/cuda-extension-replay --platform xenium --prepared-xenium /path/to/verified-xenium
```

A full source-file preparation route is also documented in
[data preparation](data.md). Run stages sequentially, without overlapping
numerical workloads:

```text
python scripts/run_cuda_extension.py --workspace ../Project/cuda-extension-replay --stage selection
python scripts/run_cuda_extension.py --workspace ../Project/cuda-extension-replay --stage selector-crossover
python scripts/run_cuda_extension.py --workspace ../Project/cuda-extension-replay --stage released-cuda
python scripts/run_cuda_extension.py --workspace ../Project/cuda-extension-replay --stage whole-xenium
python scripts/run_cuda_extension.py --workspace ../Project/cuda-extension-replay --stage interrupted-cpu
python scripts/run_analyses.py --workspace ../Project/cuda-extension-replay --suite second --config-id second_xenium_g064
python scripts/run_selection_benchmark.py summarize --workspace ../Project/cuda-extension-replay --output results/selection-replay
python scripts/export_cuda_replay.py --workspace ../Project/cuda-extension-replay --output results/released-replay
python scripts/plot_cuda_validation.py --results-dir results/selection-replay --output-dir figures/selection-replay --include-whole-input
```

The output workspace retains attempt-specific logs, graphs, consumer arrays,
validation details and process receipts. Existing attempts are preserved on
resumption, including failures; a retry requires a new attempt tag/workspace.
Published CSV/JSON summaries are separate from the historical tables.

## Later agreement refinement

The [precision and agreement follow-up](AGREEMENT_AND_PRECISION.md) independently
resolves observed support and consumer differences across these saved graphs,
including the five released replays. It rescans all reference candidates for
37 disputed rows, uses exact covariance certificates and raw float64/ID
ordering, and retains float64 corrected CSR weights. All corrected paths agree
on support and actual ordered consumers. This optional CPU postprocess has
separate measured costs; the unrefined results and CUDA timing boundaries in
this report remain unchanged. It is not an independent all-query oracle or a
claim of exact default-backend interchangeability.
