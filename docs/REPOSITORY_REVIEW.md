# Repository review — 11 November 2026

This update checks the project against the supplied proposal and improves its
GitHub presentation, using [ProteinMPNN](https://github.com/dauparas/ProteinMPNN)
as a reference for clear installation, code organization, examples and outputs.
The initial presentation pass preserved the scientific implementation and
recorded benchmark outcomes. The subsequent CUDA extension adds an automatic
selector and new experiments in separate result directories; historical
measurements remain preserved.

## Proposal assessment

The [proposal audit](PROPOSAL_AUDIT.md) maps the three numbered aims and the
appendix to source and saved evidence. The November extension adds the
[automatic selector](AUTOMATIC_SELECTION.md), a [fresh CUDA installation](FRESH_CUDA_20261111.md),
[full PRISM training](FULL_PRISM_20261111.md) on paired spatial RNA/protein data,
and [complete Xenium experiments](CUDA_XENIUM_20261111.md). These reports retain
the scopes and numerical disagreements needed to assess each aim. Identical
model inputs and observed CUDA training variation preclude an accuracy ranking
among the four PRISM prior backends in the paired-data experiment.

## Presentation changes

- Rebuilt the main README around an overview figure, installation, runnable
  examples, representative results, code organization and scope.
- Added a vector methods illustration, a documentation index and an examples
  guide with output descriptions and saved-reference access.
- Restored a root third-party notice, documented the unassigned original-code
  license and repaired the six broken local documentation references.
- Added a current repository checker alongside the historical upload validator.
  Historical verification JSON and result tables remain preserved records.

## Initial presentation-pass checks

The existing Windows Python 3.12 CPU environment was used with this checkout's
`src` directory explicitly placed first on the import path. The imported
`covet_compact` path was checked; these runs used the current source rather than
an older installed copy.

| Check | Result |
|:--|:--|
| Portable regression suite | **21 passed, 1 skipped**, 1.81 seconds. The skip is the optional external archived-graph fixture. |
| Regression suite with the preserved external fixture supplied | **22 passed**, 1.83 seconds. |
| Synthetic example with shared-zero policy | **Passed**: 48 cells, 12 genes, three consumer neighbors; roots and pair distances equal after reload. |
| CLI module help | **Passed**; explicit transform choice is required. |
| Documentation/API snippets | Both README construction and saved-reference snippets passed against this checkout. |
| Live repository check | Local Markdown/HTML links, Markdown anchors, SVG XML, Python syntax, frozen selections and saved-result counts checked with `scripts/check_repository.py`. |
| Presentation preview | README rendered in Chromium and overview SVG inspected at desktop and narrow widths. |

Example outputs and preview files were generated outside the repository.
The check commands for a new installation are:

```sh
python -m pytest tests -q -p no:cacheprovider
python examples/run_example.py --output example-output --zero-policy
python -B scripts/check_repository.py
```

The repository checker validates structure and preserved data; it does not
replace runtime tests or rerun benchmarks. `scripts/verify_package.py` is the
older upload-folder audit: it checks historical byte inventories and excludes
Git metadata. It is unsuitable as a pass/fail check of an evolving Git checkout.
The [historical verification](../verification/README.md) documents its original
use and receipts.

That initial presentation pass did not rerun data acquisition, CUDA execution
or training. Earlier real-data checks remain documented in
[REAL_DATA_REPRODUCTION.md](REAL_DATA_REPRODUCTION.md).

## Subsequent CUDA and workflow extension

A new noneditable wheel was installed in a fresh Windows Python environment
with Torch 2.7.1+cu128 and matching PyG extensions. All **35 installed-package
tests** passed, including the historical external graph fixture and 13 selector
regressions. Compiled CUDA linear algebra and PyG CUDA forward/backward checks
passed on the RTX 5080. A 48-cell synthetic CPU/CUDA comparison agreed exactly
on stored graph weights, indices and released-consumer outputs. Package and
receipt hashes are in [fresh_cuda_20261111.json](../verification/fresh_cuda_20261111.json).

The complete released PRISM workflow finished **12 primary training/inference
runs** (four backends × three seeds) and a separate native same-seed repeat.
All primary predictions were finite, domain clustering converged, and timings
passed suspension checks. Training used genuine paired data with 1,742 held-out
protein locations, separate truth and observed-only donors. The
[full report](FULL_PRISM_20261111.md) records preprocessing, runtime compatibility
shims, baselines, prediction metrics, stochastic variation and limitations.
An independent artifact audit passes **18 input checks** and **25 checks for
each of 13 model output/checkpoint sets**, including checkpoint dimensions,
hashes, held-out RMSE recomputation and training-protocol settings.

The [Xenium report](CUDA_XENIUM_20261111.md) records the new guarded graph runs
and automatic-selection comparisons separately from the original 201-run study.
No historical result table is replaced by these measurements.

All **38 graph workers** complete with valid timings: 33 new selector runs and
five released-path replays. The selector's 27 small-input runs agree exactly on
ordered consumers. Complete-input compact/automatic results differ from bounded
dense on one query at G64 and four at G243; automatic outputs agree exactly
with their selected fixed compact outputs. Independent full-G64 SVD/edge/cutoff
validation passes all ten released-policy numerical checks. The CPU float64
retry now completes with exact consumer agreement; the CUDA float64/float32
replays retain three/four differing consumer rows. The reports preserve slower
cases and these failures of exact agreement.

Current repository checks cover Python syntax, local links/anchors, five SVG
figures, rectangular CSV tables, all frozen selection hashes and preserved
study counts. PNG/SVG/PDF experiment figures were inspected, and the README
was checked in Chromium at desktop and narrow widths. The structural checker
does not recompute numerical results.
