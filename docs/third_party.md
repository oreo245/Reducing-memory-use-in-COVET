# Upstream code and licensing

The package includes the unchanged PRISM `prior.py` from [PRISM_Tutorial commit bb68591](https://github.com/musg-create/PRISM_Tutorial/commit/bb68591a58f455d0b8be49be6feb94a5633fa24b). It lives in [the vendor directory](../src/covet_compact/_vendor/prism/) with the original MIT license, commit metadata and source manifest. Its copyright notice is **Copyright (c) 2024 School of Computer Science and Engineering, SCUT**. Keep the license with copies of the vendored code.

The compact implementation, adapter, zero-policy wrapper and saved-factor helper are outside that vendor directory. Their names do not imply endorsement by PRISM's authors. The loader imports only the bundled prior needed for the tested non-training workflow; this is not a complete PRISM distribution.

The AnnData adapter records the ENVI preprocessing contract at commit `138464fa177f3a8483c8a2ddf0423de8128d0c4d`. [ENVI](https://github.com/dpeerlab/ENVI) supplies the original COVET workflow. Its source tree is not bundled, and the example does not require ENVI installation or training.

Third-party Python dependencies are installed through their own distributions and retain their own licenses. They are not copied into this folder. The Xenium and MERFISH inputs are also not bundled; see [data provenance](data.md). A software license for an analysis repository does not automatically grant redistribution rights for every linked dataset.

Xenium source credit belongs to Doron Haviv, Jan Remsik, Adrienne Boire and Dana Pe'er (2024), [Zenodo DOI 10.5281/zenodo.10712720](https://doi.org/10.5281/zenodo.10712720), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [archived official record](../data/provenance/zenodo_10712720.json) supplies these names and terms. Frozen selection metadata retains source identifiers with the documented subset/gene-panel choices. It does not include expression or coordinates. MERFISH dataset redistribution terms were not established, and no real-data fixture is included.

No license or author list has been assigned to the local project. PRISM's MIT license covers the vendored code. Choose a license for the original work if you want to offer it for reuse; the [upload checklist](../UPLOAD_CHECKLIST.md) records this decision.

The November full-training experiment also acquires genuine paired spatial
RNA/ADT from Xuhua Yan's *Datasets used in SpaMosaic's experiments*, version 1.1
(2024), [Zenodo DOI 10.5281/zenodo.12654113](https://doi.org/10.5281/zenodo.12654113),
under CC BY 4.0. It downloads only the human lymph-node S1 pair and retains
member CRC/SHA256 records. Molecular data and the separately acquired complete
PRISM model checkout remain outside the tracked repository. See
[the experiment](FULL_PRISM_20261111.md) and
[root notices](../THIRD_PARTY_NOTICES.md).
