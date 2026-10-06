# Archived protocols and supporting evidence

The three text files here are exact byte copies of the completed phase's
locked [second-input protocol](SECOND_INPUT_PROTOCOL.txt),
[scaling protocol](SCALING_PROTOCOL.txt), and
[dated amendments](AMENDMENTS_NEW.txt). Their old path names, source hashes,
and deadline describe that historical execution. The `.txt` extension keeps
historical links from looking like current setup instructions.

Use [reproduction.md](../reproduction.md) for current commands. Each invocation
uses explicit inputs and a new workspace. The initial packaging check did not
download data or run scaling jobs. The later [real-data review](../REAL_DATA_REPRODUCTION.md)
records the separate complete-section acquisition and CPU check.

The [final tables](../../results/) retain the numerical outcomes, including
slower, nonqualifying, interrupted, and not-run rows. Per-configuration audits,
scope records, execution records, the final phase checks, and lightweight
worker/process records are in [results/evidence](../../results/evidence/).
Historical `runs/...` table paths identify records under
`results/evidence/runs/...` here, or under `runs/...` in a reproduced workspace.
Audit artifact hashes describe the original bytes, including excluded arrays.
They are not hashes of rewritten public copies.

Only local location metadata was normalized in public evidence: the interpreter
in two CSV command columns, and absolute local paths in supporting JSON records.
All other CSV values and all recorded numerical outcomes are unchanged.
The historical dependency snapshot removes its machine-specific editable
installation line. It is evidence, not the installation command for this
package. [Source/copy hashes](../../verification/evidence_packaging_changes.json)
record which files are exact copies and which have different packaged hashes.

Large expression files, graphs, independent arrays, and factor sidecars stay in
the original project. The [excluded inventory](../../verification/excluded_artifacts.json)
lists each current excluded artifact's size, an existing audit hash when
available, and how it is regenerated. Unknown hashes are explicitly null;
packaging did not rehash or regenerate those arrays. Console logs, superseded
drafts, old result snapshots, environments, and caches are also excluded.

Input checksums and archived source records are in
[data/provenance](../../data/provenance/). The frozen selection metadata in
[reproduction/settings](../../reproduction/settings/) is included because it
determines the exact cell/gene/check identities. It contains no expression
matrix. Obtain expression inputs using [data/README.md](../../data/README.md).

Comment-only source changes, portable script changes, and rewritten
documentation have separate records in [verification](../../verification/).
Original directories and historical evidence were preserved.
