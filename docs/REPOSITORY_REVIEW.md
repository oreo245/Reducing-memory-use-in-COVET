# Repository review — 11 November 2026

This update checks the project against the supplied proposal and improves its
GitHub presentation, using [ProteinMPNN](https://github.com/dauparas/ProteinMPNN)
as a reference for clear installation, code organization, examples and outputs.
The scientific implementation and recorded benchmark outcomes are unchanged.

## Proposal assessment

The [proposal audit](PROPOSAL_AUDIT.md) maps the three numbered aims and the
appendix to source and saved evidence. All three investigations are covered
within PRISM graph construction and released neighbor selection. Full trained
PRISM execution and biological accuracy are untested. The conditional automatic
hybrid selector is absent. Whole-Xenium ordering and membership discrepancies
remain visible in the results.

## Presentation changes

- Rebuilt the main README around an overview figure, installation, runnable
  examples, representative results, code organization and scope.
- Added a vector methods illustration, a documentation index and an examples
  guide with output descriptions and saved-reference access.
- Restored a root third-party notice, documented the unassigned original-code
  license and repaired the six broken local documentation references.
- Added a current repository checker alongside the historical upload validator.
  Historical verification JSON and result tables remain preserved records.

## Checks performed on this checkout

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

Fresh data acquisition, the benchmark grid, CUDA runtime execution and PRISM
training were not rerun for this presentation update. Earlier real-data checks
are described separately in [REAL_DATA_REPRODUCTION.md](REAL_DATA_REPRODUCTION.md).
