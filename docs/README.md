# Documentation

Start with the [README](../README.md) for installation and a runnable example.

## Using Compact COVET

| Guide | Contents |
|:--|:--|
| [Examples](../examples/README.md) | Synthetic workflow, saved references and AnnData CLI. |
| [CUDA setup](FRESH_CUDA_20261111.md) | Fresh environment, PyG dependencies and GPU checks. |
| [Automatic selection](AUTOMATIC_SELECTION.md) | Fixed compact/dense modes, pilots and memory estimates. |
| [Methods](methods.md) | Compact roots, distances, storage and search complexity. |
| [Numerical contract](numerical_contract.md) | Precision, zeros, ties and index conventions. |
| [Neighbor agreement and precision](AGREEMENT_AND_PRECISION.md) | Diagnose rounding versus exact ties, refine affected rows, and compare float32/64. |

## Experiments

| Report | Contents |
|:--|:--|
| [Full PRISM workflow](FULL_PRISM_20261111.md) | Paired-data training, held-out proteins and embedding evaluation. |
| [CUDA Xenium comparisons](CUDA_XENIUM_20261111.md) | Complete panels, crossover trials and released-path replays. |
| [Complete MERFISH reproduction](REAL_DATA_REPRODUCTION.md) | Fresh-source CPU check of all 2,378 cells in `mouse1_slice1`. |
| [Original scaling results](results.md) | Qualified gains, slower regimes and measurement limits. |
| [Second-input validation](second_input_validation.md) | Historical complete MERFISH and whole-Xenium checks. |
| [Proposal assessment](PROPOSAL_AUDIT.md) | Coverage of each aim and remaining scientific boundaries. |

## Reproducing and checking the work

- [Data](data.md), [sources](sources.md) and [environment](environment.md).
- [Reproduction commands](reproduction.md) and [result data dictionary](result_data_dictionary.md).
- [Current independent review](REPOSITORY_REVIEW.md) and [verification records](../verification/README.md).
- [Archived protocols](evidence/README.md) for the original study.
