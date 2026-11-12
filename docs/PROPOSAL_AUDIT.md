# Proposal coverage audit

Reviewed **11 November 2026** against *Reducing memory use in COVET*, the
five-page `MLSCSG_project (3).pdf` supplied alongside this repository.

**Verdict: the three numbered research aims have been investigated and are
supported by implementation and saved results.** Fresh CUDA installation and
automatic compact/dense selection are now tested. The complete paired-modality
PRISM comparison also passes through training and held-out evaluation. All
**38 new graph workers** complete with valid timings: 33 selector runs and
five released-method replays. Complete Xenium comparisons retain small but real
consumer differences on CUDA. The project does not establish a universal
speedup or universal preservation of neighbors.

This is a review of the checked-in source, tests, tables, manifests and
verification receipts. The audit itself reviews saved evidence; its historical
section preserves the October study's **201 scaling workers and 54 paired
comparisons**. Separately identified November execution does not replace or
increase those historical counts.

## Requirement matrix

**Complete** means the proposed investigation is present with evidence; it
does not mean the experiment produced a favorable result in every case.
**Partial** identifies a broader interpretation with an untested boundary.
**Missing** means no implementation or result was found for that item.

| Proposal item | Status | Evidence and assessment |
|---|---|---|
| Compact square-root representation with a common ridge; avoid retaining every dense G × G matrix (pp. 1–4). | **Complete** | [`core.py`](../src/covet_compact/core.py) implements Gram/SVD factors, shared statistics and requested-row root reconstruction. Factors have shape N × G × min(k,G), with no deliberate positive-mode truncation. [`methods.md`](methods.md) explains the common ridge, global mean and k−1 normalization. |
| Compute the same squared root/Frobenius AOT distance from factor products (pp. 1, 4–5). | **Complete** | `factor_norms`, `pair_distances` and the cancellation fallback in [`core.py`](../src/covet_compact/core.py) calculate factor-based distances. [`search.py`](../src/covet_compact/search.py) and [`prism_compact_adapter.py`](../src/prism_compact_adapter.py) search candidates without allocating every dense root. [`analyze_outputs.py`](../scripts/analyze_outputs.py) uses independently constructed SciPy-SVD roots and direct Frobenius differences as an oracle. Search remains exhaustive and quadratic in N. |
| **Aim 1:** compare float32 and float64 with the original calculation (p. 1). | **Complete** | [`scaling_runs.csv`](../results/scaling_runs.csv) contains 60 factor32 and 60 factor64 workers, alongside native/packed references. All 402 original/shared-policy numerical graph checks pass the locked bounds in [`scaling_compatibility.csv`](../results/scaling_compatibility.csv). [`numerical_contract.md`](numerical_contract.md) states the precision and tolerance rules. Construction in the benchmark is float64; factor storage/search varies. This is not a comparison of two fully float32/float64 pipelines. |
| **Aim 1:** examine identical/nearly identical neighborhoods, cancellation, zeros and resulting order changes (pp. 1, 4). | **Complete, bounded** | [`test_zero_distance_contract.py`](../tests/test_zero_distance_contract.py) covers identical/reordered/sign-equivalent neighborhoods, a near-identical perturbation, tiny positive versus zero edges, underflow, ties and duplicate-only failures. [`prism_zero_contract.py`](../src/prism_zero_contract.py) adds an optional sufficient equality certificate. Original and amended results remain separate in the compatibility/discrepancy tables. The certificate does not solve all equal covariances, near-equality or positive-distance ties. |
| **Aim 2:** run compact and original paths on the same small MERFISH and Xenium inputs and measure memory/runtime (p. 1). | **Complete** | Xenium scaling covers ten frozen configurations with N=512–8192, G=64/128/243 and spatial k=6/12/24/48. The complete 2,378-cell, 254-gene MERFISH example is documented in [`REAL_DATA_REPRODUCTION.md`](REAL_DATA_REPRODUCTION.md), with a saved acquisition/validation receipt in [`real_data_results.json`](../verification/real_data_results.json). A second complete MERFISH section and a whole-object Xenium comparison provide additional evidence in [`second_input_validation.md`](second_input_validation.md). Matched selections and preparation boundaries are retained under [`reproduction/settings`](../reproduction/settings/) and [`data/provenance`](../data/provenance/). |
| **Aim 3:** integrate the method into PRISM and measure downstream memory/runtime (p. 1). | **Complete for the tested graph/consumer and trained S1 workflow** | [`prism_compact_adapter.py`](../src/prism_compact_adapter.py) supplies compact construction, graph remapping and exported neighbor metadata. The pinned, unchanged PRISM [`prior.py`](../src/covet_compact/_vendor/prism/prior.py) supplies the actual sparse consumer. The new [paired RNA/ADT PRISM workflow](FULL_PRISM_20261111.md) completes preprocessing, training, checkpoint reload, inference, held-out protein imputation and embedding evaluation for all four backends × three seeds, plus a native same-seed repeat. Ordered donors and model inputs agree; training-output differences do not establish backend accuracy or neural-training speed rankings. |
| **Aim 3:** check whether rounding changes retained neighbors (p. 1). | **Complete** | The audit compares actual ordered consumer selections and separately records support, membership, ordering, zeros and cutoff ties. Historical [`scaling_compatibility.csv`](../results/scaling_compatibility.csv) and [`discrepancies.csv`](../results/discrepancies.csv) are preserved. New [selector comparisons](../results/selection_20261111/comparisons.json) and [independently audited released replays](../results/cuda_replay_20261111/released_compatibility.csv) show exact small-input results but remaining complete-input CUDA differences. Failures are excluded from qualified speedup claims; sampled G243 differences are not classified as proven ties. |
| Show when compact factors help, by how much, and where larger neighborhoods/rounding become limitations (pp. 1, 5). | **Complete** | [`scaling_summary.csv`](../results/scaling_summary.csv) retains all 54 paired comparisons with three repetitions each: 44 qualify, of which 39 are faster and five slower. [`results.md`](results.md) reports large-G/small-k gains, large-k slowdowns, memory reversals and nonqualifying ties. Multiple baseline comparisons reuse runs and are not independent workloads. |
| Possible hybrid that automatically selects compact versus dense when cheaper (p. 5). | **Complete within tested regimes; optional extension** | [`selection.py`](../src/covet_compact/selection.py) implements explicit compact/dense modes and automatic selection using host/device memory estimates and bounded same-reference construction/search pilots. All 33 selector workers pass numerical/persistence checks; auto selects the faster eligible fixed backend in 9/9 matched small decisions and both complete-panel single runs. Its total time includes pilot overhead and can exceed the selected fixed method. See [the selector contract](AUTOMATIC_SELECTION.md) and [final evidence](../results/selection_20261111/comparisons.json). |

## What the historical results establish

The checked-in CSVs support the following specific conclusions:

- **Larger panel, small neighborhood:** at Xenium N2048/G243/k6 on CPU,
  factor32 takes a median adjusted 6.637 seconds versus 15.877 seconds for
  packed sklearn, a qualified **2.392×** ratio. Recorded median host working
  set is about **0.640 GiB versus 3.060 GiB**. The sklearn reference uses
  float32 features with library-dependent accumulation; this is not bitwise
  matched arithmetic.
- **Large neighborhoods can lose:** at N2048/G128/k48 on CPU, factor64 takes
  40.315 seconds versus 8.449 seconds for packed, with higher recorded host
  working set and more logical representation bytes. This directly addresses
  the limitation anticipated in the proposal.
- **Exact compatibility is conditional:** all 402 scaling numerical graph
  checks pass, but only 44 of 54 three-repeat performance comparisons meet
  the shared-policy exact ordered-consumer gate. Under the original policy,
  only 24 of 54 comparisons meet all-pairs qualification. The optional shared
  policy is a declared behavior amendment, applied to both compared paths.
- **Historical whole Xenium limits:** G64 retains all 74,132 supplied cells.
  Factor64 CUDA still differs in order for three query rows after the shared
  policy; factor32 CUDA also has a membership difference. The factor64 CPU
  attempt was interrupted with detected system suspension and has no valid
  completed timing. Full-panel G243 native execution was resource-excluded.
- **MERFISH is the stronger complete-input result:** all eight methods on
  the 5,235-cell/G254 second section match their same-device baseline's
  ordered consumer outputs under both policies. The separate 2,378-cell/G254
  CPU reproduction agrees between factor64 and packed sklearn. Both sections
  come from the same MERFISH source; they are not independent platforms.

Timings above use guarded process wall time minus measured diagnostic extras,
not a directly timed process with diagnostics removed. Host memory peaks include
diagnostics. These scope limits are defined in
[`result_data_dictionary.md`](result_data_dictionary.md).

## Fresh November validation

- **Fresh installed CUDA runtime completed.** A separate Windows environment
  uses PyTorch 2.7.1/CUDA 12.8 on an RTX 5080 Laptop GPU. The regular wheel used
  for the November experiments passed **35 installed-package tests**, including 13 selector tests,
  three actual CUDA selector cases and the archived MERFISH replay. Independent
  factor/root checks, a CPU/CUDA synthetic graph comparison, and PyG/scatter/
  sparse forward/backward checks pass. See the [installation report](FRESH_CUDA_20261111.md)
  and [machine-readable receipt](../verification/fresh_cuda_20261111.json).
- **Automatic selection completed on three small regimes.** The new study
  contains three fresh repetitions per mode at N2048/G243/k6, N2048/G128/k48
  and N2048/G64/k96: **27 successful runs**. All sampled numerical checks and
  actual ordered/member-wise consumer comparisons pass. Auto selects the
  faster fixed backend in **9/9** eligible matched decisions. This is a
  bounded empirical result, not a universal crossover rule. The pilot cost
  remains part of automatic pipeline time. The k96 case extends the archived
  study and is explicitly labeled as a new neighborhood-stress scope.
- **Full trained PRISM comparison completed.** All **12 primary CUDA models
  and one native same-seed repeat** finish the released workflow on genuine
  paired lymph-node RNA/ADT at 3,484 locations, using 3,000 RNA HVGs and 31
  proteins with 1,742 held-out ADT rows. Primary training reaches its declared
  early-stopping condition after **209–421 epochs**; predictions are finite,
  embedding evaluations converge, and guarded timings pass. Every primary
  model improves on the observed global-mean (**0.5961**) and five-donor mean
  (**0.5810**) held-out RMSE baselines. Mean RMSE is native **0.5204**, dense
  **0.5110**, compact **0.5080** and auto **0.5222**. These values describe
  normalized log1p ADT space and do **not** rank backend biological accuracy:
  all four methods supply the same 17,420 ordered donor IDs and identical
  model-input hashes. A native same-seed repeat changes RMSE from **0.5088
  to 0.5207**, demonstrating CUDA variability and early-stop sensitivity.
  [Workflow details](FULL_PRISM_20261111.md) and [saved execution records](../results/prism_workflow_20261111/)
  retain the controlled mask, leakage checks, metrics, timings and checkpoints.
  The final independent audits pass **18 input checks** and **25 artifact
  checks for each of 13 models**, including checkpoint feature shapes and
  independently recomputed held-out RMSE.
- **Complete Xenium selector execution and comparisons completed.**
  All **six** new CUDA runs retain **74,132 cells** at G64 and G243 with compact,
  independent bounded dense and auto. Combined with the 27 small runs, all
  **33 selector workers** pass numerical samples, persistence/consumer replay
  checks and timing guards. Each complete-panel method has one run, so its
  measured cost is descriptive rather than a repeated performance estimate.

  | Complete panel | Dense | Compact | Auto | Auto choice / included pilot |
  | --- | ---: | ---: | ---: | --- |
  | G64, k6 | 283.266 s | 111.534 s | 112.858 s | Compact / 1.306 s |
  | G243, k6 | 639.070 s | 133.286 s | 130.764 s | Compact / 2.136 s |

  Auto chooses the faster fixed backend in both panels, in addition to 9/9
  matched small decisions. G243 peak Torch allocation is **8,815,257,088 bytes**
  for dense and **470,039,552 bytes** for compact/auto; these counters exclude
  some driver/library/device memory. Compact/auto versus the new dense backend
  have **one differing consumer query at G64** (a membership change) and
  **four at G243** (one membership change, three order-only changes).
  Retained-support symmetric difference is **12 edges per panel**. Auto's
  consumers exactly match its chosen fixed compact backend on both panels.
  New G243 numerical validation is sampled; no exhaustive disputed-cutoff
  oracle establishes that these changes are ties. The measured time reductions
  against this dense backend therefore do not qualify as exact-consumer
  speedups. [Final comparisons](../results/selection_20261111/comparisons.json)
  retain every discrepancy.
- **Released G64 CUDA and CPU replays completed.** All five guarded methods
  finish on the complete 74,132-cell input without caps or detected suspension.
  The previously interrupted factor64 CPU method now completes in **717.661 s
  process time**, with adjusted primary time **715.744 s** versus **142.651 s**
  for packed sklearn CPU. It matches all **74,132 ordered consumer rows**
  under both policies; the qualified single-run baseline/method ratio is
  **0.1993**, a slowdown. This compares factor64 search with a float32-feature,
  library-accumulation sklearn reference and is not matched arithmetic.
  Released CUDA factor64 and factor32 remain nonqualifying after the shared
  policy, with **three** and **four** differing consumer rows respectively.
  Adjusted released CUDA times are packed **43.424 s**, factor32 **137.682 s**
  and factor64 **214.321 s**. These use a different construction/task boundary
  from the new selector; no global-fastest-backend claim follows.

  The independent G64 audit checks all **10 original/shared-policy rows**
  numerically, using full **74,132-cell SVD roots**, **2,223,983 union edges**
  and **23 disputed-query cutoff scans**. Numerical passing does not erase
  the CUDA consumer failures. See [replay results](../results/cuda_replay_20261111/released_replay.json),
  [compatibility details](../results/cuda_replay_20261111/released_compatibility.csv)
  and [scopes/guards](CUDA_XENIUM_20261111.md).

The new dense selector backend independently constructs covariances and roots
in bounded chunks and keeps weighted upper features. It does not demonstrate
that the unmodified native G243 allocator, whose float64 covariance array alone
requires 35,019,363,744 bytes, fits the historical memory guard. New selector
timings measure graph selection/construction/search plus the actual consumer,
including automatic pilots. They are not directly interchangeable with the
historical subtraction-based adjusted process times.

## Independent correctness review

The later [independent review](REPOSITORY_REVIEW.md) reconciles the original
201 workers and 54 summaries against raw receipts, recomputes new selector
graph/consumer differences and replays all 13 PRISM checkpoints on CPU.
No fabricated benchmark or training measurements were found in the checked
records. It also fixes three API issues outside the measured input sizes:
non-self spatial-neighbor bounds on small references, the exactly-k-cells
batch fallback, and unsupported integer storage. The corrected regular wheel
passes **51 tests**, including 16 new regressions; earlier 35-test receipts
continue to identify their original code snapshot.

Two proposal bibliography details need correction: COVET appears in
**Nature Biotechnology**, and the PRISM preprint was posted on **5 February
2026**. The cited works are real. [Sources](sources.md) and the
[primary-reference receipt](../verification/integrity_review_20261111/source_reference_audit.json)
record the corrected references. The supplied PDF itself has not been altered.

The [agreement/precision follow-up](AGREEMENT_AND_PRECISION.md) adds an optional
original-expression float64 refinement, with 73 installed-package tests. Its
all-candidate rescans of 37 disputed rows make the corrected G64/G243 paths
agree on retained support and actual ordered consumers. This explicitly shared
postprocess leaves the original results intact; it does not establish default
backend arithmetic equivalence.

## Remaining boundaries

All declared new execution and comparison tasks are complete. The matched
PRISM result on one paired section does not establish universal biological
accuracy or preservation of neighbors across datasets. Historical and fresh
zero/tie/order failures remain part of the evidence; successful cases do not
erase them. The default complete G243 comparison has sampled numerical validation;
the follow-up adds full-candidate scans for ten disputed rows, while an
independent cutoff oracle for all query rows remains unrun. The unmodified native G243 allocator remains
resource-excluded; the independently bounded dense path does not remove that
limitation.

The optional selector is implemented and tested, with decisions and overhead
recorded. Its local pilot estimates and memory guards have practical limits;
choosing a backend is separate from proving consumer equivalence or a net
automatic-pipeline speed gain.

Reproduction requires separately acquired expression data; this repository
preserves manifests, frozen selections, scripts and compact receipts rather than
distributing all dense numerical artifacts. The recorded fresh Windows CPU
package check passed 22 tests with an explicitly supplied optional archived
fixture ([receipt](../verification/review_runtime_checks.json)). Fresh CUDA
testing is established separately by the new installation receipt. Neither
receipt establishes another operating system, GPU/runtime combination or a
rerun of the historical scaling grid. These finite tested cases do not establish
CUDA equivalence for all shapes, inputs or hardware.

## Audit source

The supplied proposal's SHA256 is
`84133d9684d4ef35a429668ebdf2e29e67607bfd852d2ef5a0c0af604aed7995`.
Its three numbered aims appear on page 1; the derivation occupies pages 2–4;
large-neighborhood complexity and the conditional hybrid suggestion appear on
page 5. Page references above refer to that document. The proposal PDF is an
external source and is not required for package installation.
