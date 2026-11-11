# Proposal coverage audit

Reviewed **11 November 2026** against *Reducing memory use in COVET*, the
five-page `MLSCSG_project (3).pdf` supplied alongside this repository.

**Verdict: the three numbered research aims have been investigated and are
supported by implementation and saved results, within a PRISM graph and
neighbor-selection boundary.** The project shows both useful regimes and
failures of exact neighbor agreement. It does not establish a complete trained
PRISM workflow, a universal speedup, or universal preservation of neighbors.

This is a review of the checked-in source, tests, tables, manifests and
verification receipts. No numerical experiments, model training or benchmark
grid were rerun for this audit. Historical passing receipts are identified as
historical evidence, rather than fresh execution.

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
| **Aim 3:** integrate the method into PRISM and measure downstream memory/runtime (p. 1). | **Complete at graph/consumer boundary; partial for end-to-end PRISM** | [`prism_compact_adapter.py`](../src/prism_compact_adapter.py) supplies compact construction, graph remapping and exported neighbor metadata. The pinned, unchanged PRISM [`prior.py`](../src/covet_compact/_vendor/prism/prior.py) supplies the actual sparse consumer. Timed workers include construction, search, the shared policy, consumer selection and output. Full PRISM training, learned integration quality and biological prediction accuracy have not been evaluated. |
| **Aim 3:** check whether rounding changes retained neighbors (p. 1). | **Complete** | The audit compares actual ordered consumer selections and separately records support, membership, ordering, zeros and cutoff ties. See [`scaling_compatibility.csv`](../results/scaling_compatibility.csv), [`discrepancies.csv`](../results/discrepancies.csv) and [`second_input_validation.md`](second_input_validation.md). Failures are retained and excluded from qualified speedup claims. Numerical agreement alone is not treated as exact neighbor agreement. |
| Show when compact factors help, by how much, and where larger neighborhoods/rounding become limitations (pp. 1, 5). | **Complete** | [`scaling_summary.csv`](../results/scaling_summary.csv) retains all 54 paired comparisons with three repetitions each: 44 qualify, of which 39 are faster and five slower. [`results.md`](results.md) reports large-G/small-k gains, large-k slowdowns, memory reversals and nonqualifying ties. Multiple baseline comparisons reuse runs and are not independent workloads. |
| Possible hybrid that automatically selects compact versus dense when cheaper (p. 5). | **Missing; optional extension** | The proposal says a hybrid could be used if appropriate. No automatic method-selection policy or calibrated selector was found. Existing results support manual choice by regime; the hybrid is not one of the three numbered deliverables. |

## What the results establish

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
- **Whole Xenium remains limited:** G64 retains all 74,132 supplied cells.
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

## Remaining boundaries

An end-to-end PRISM claim would need execution through the trained model and
evaluation of its outputs. A claim of universal neighbor preservation would
need a solution and validation for the retained zero/tie/order failures. Neither
claim is established by the current evidence, and neither should be added to
the repository description.

The optional hybrid selector remains future work. It should account for N, G,
k, precision, device, memory and the relevant consumer contract, rather than
assuming a single crossover formula guarantees measured performance.

Reproduction requires separately acquired expression data; this repository
preserves manifests, frozen selections, scripts and compact receipts rather than
distributing all dense numerical artifacts. The recorded fresh Windows CPU
package check passed 22 tests with an explicitly supplied optional archived
fixture ([receipt](../verification/review_runtime_checks.json)). That receipt
does not establish fresh CUDA testing, another operating system, or a rerun of
the scaling grid.

## Audit source

The supplied proposal's SHA256 is
`84133d9684d4ef35a429668ebdf2e29e67607bfd852d2ef5a0c0af604aed7995`.
Its three numbered aims appear on page 1; the derivation occupies pages 2–4;
large-neighborhood complexity and the conditional hybrid suggestion appear on
page 5. Page references above refer to that document. The proposal PDF is an
external source and is not required for package installation.
