"""Compare the complete original MERFISH section on CPU, outside the upload folder."""

import argparse
import csv
import datetime as dt
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

PACKAGE = Path(__file__).resolve().parents[1]
SCRIPTS = PACKAGE / 'scripts'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if workspace.is_relative_to(PACKAGE):
        parser.error('Keep downloaded data and real-data outputs outside the upload folder.')
    if not (workspace / 'workspace_manifest.json').is_file():
        parser.error('Run scripts/setup_workspace.py first.')
    prepared_dir = workspace / 'data/original_merfish'
    prepared = json.loads((prepared_dir / 'prepared_manifest.json').read_text())
    authority_path = PACKAGE / 'data/provenance/merfish_mouse1_slice1_boundary.json'
    authority = json.loads(authority_path.read_text())
    if prepared['archived_boundary_manifest_sha256'] != digest(authority_path):
        raise ValueError('Prepared input was checked against a different section manifest.')
    for name, identity in prepared['prepared_files'].items():
        if digest(prepared_dir / name) != identity['sha256']:
            raise ValueError(f'Prepared input changed: {name}')

    imports = {}
    for name in ['covet_compact', 'prism_compact_adapter', 'prism_compact_io', 'prism_zero_contract']:
        path = Path(importlib.import_module(name).__file__).resolve()
        if not path.is_relative_to(Path(sys.prefix)) or path.is_relative_to(PACKAGE):
            raise ImportError(f'{name} must come from the installed package.')
        source = PACKAGE / 'src' / name.replace('.', '/')
        source = source / '__init__.py' if source.is_dir() else source.with_suffix('.py')
        if digest(path) != digest(source):
            raise ImportError(f'Reinstall the edited package before running {name}.')
        imports[name] = str(path.relative_to(Path(sys.prefix))).replace('\\', '/')

    # Keep this new check separate from the locked scaling configurations.
    run_root = workspace / 'real_data_example'
    run_root.mkdir(exist_ok=False)
    for folder in ['settings/selections', 'runs', 'logs', 'results']:
        (run_root / folder).mkdir(parents=True)
    settings = run_root / 'settings/selections'
    with np.load(prepared_dir / 'metadata.npz', allow_pickle=False) as metadata:
        cells, genes, rows = metadata['cell_ids'], metadata['genes'], metadata['source_rows']
        n, g = len(cells), len(genes)
        if (n, g) != (2378, 254) or set(metadata['batches']) != {'mouse1_slice1'}:
            raise ValueError('Expected every cell and gene of the original complete section.')
        np.savez_compressed(settings / 'identities.npz', cell_ids=cells, gene_ids=genes, source_rows=rows)
    seed = 270927
    root_ids = np.sort(np.random.default_rng(seed).choice(n, size=34, replace=False))
    pairs = np.vstack(([[0, n - 1], [458, 1540]],
                       np.random.default_rng(seed).integers(0, n, size=(2048, 2))))
    observed = np.flatnonzero(np.random.default_rng(seed).random(n) >= .1)
    values = {'rows': np.arange(n), 'genes': np.arange(g), 'roots': root_ids,
              'pairs': pairs, 'observed': observed}
    for name, value in values.items():
        np.save(settings / f'{name}.npy', value)
    config_id = 'example_merfish_mouse1_g254'
    config = {'id': config_id, 'suite': 'real_data_example', 'fixture_path': '../data/original_merfish',
              'n': n, 'g': g, 'k': 6, 'k_env': 30, 'k_top': 5,
              'row_indices': 'settings/selections/rows.npy',
              'gene_indices': 'settings/selections/genes.npy',
              'root_ids': 'settings/selections/roots.npy',
              'pairs': 'settings/selections/pairs.npy',
              'observed_ids': 'settings/selections/observed.npy',
              'selected_identities': 'settings/selections/identities.npz',
              'root_count': len(root_ids), 'pair_count': len(pairs), 'observed_count': len(observed),
              'selection_scope': 'New complete-section CPU check; not a frozen scaling repetition.'}
    (run_root / 'settings/configurations.json').write_text(json.dumps({'configurations': [config]}, indent=2)+'\n')
    (run_root / 'workspace_manifest.json').write_text(json.dumps({
        'scope': config['selection_scope'], 'source_section_manifest_sha256': digest(authority_path),
        'python': sys.version.split()[0], 'packages': {
            name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'torch', 'scikit-learn', 'anndata', 'scanpy']},
        'selection_files': {path.name: digest(path) for path in sorted(settings.iterdir())},
        'sample_rule': 'Seed 270927 independently reset for roots, pairs and observed mask; two named pair checks are added.'}, indent=2)+'\n')

    sys.path.insert(0, str(SCRIPTS))
    from run_guarded import run as guarded
    process_checks = {}
    for family in ['packed_sklearn', 'factor64']:
        tag = f'{config_id}__{family}__cpu__r0'
        record = guarded(['-B', str(SCRIPTS / 'benchmark_worker.py'), '--workspace', str(run_root),
                          '--config-id', config_id, '--family', family, '--device', 'cpu', '--repeat', '0'],
                         tag, workspace=run_root)
        process_checks[family] = {'exit_code': record['exit_code'], 'cap_reason': record['cap_reason']}
        if record['exit_code'] or record['cap_reason']:
            raise RuntimeError(f'{family} failed; inspect external logs and result.json.')
    audit = guarded(['-B', str(SCRIPTS / 'analyze_outputs.py'), '--workspace', str(run_root),
                     '--config-id', config_id], config_id + '__independent_audit', workspace=run_root)
    if audit['exit_code'] or audit['cap_reason']:
        raise RuntimeError('Independent audit failed; its original records are preserved.')
    with (run_root / f'results/compatibility_{config_id}.csv').open(newline='') as file:
        checks = list(csv.DictReader(file))
    summary = json.loads((run_root / f'results/analysis_{config_id}.json').read_text())

    from prism_compact_io import StoredReference
    model_root = run_root / f'runs/{config_id}__factor64__cpu__r0'
    stored = StoredReference(model_root / 'reference')
    requested = np.asarray([[0, n - 1], [458, 1540]])
    distances = stored.distances(requested)
    raw_distances = stored.model.distances(requested)
    groups = stored.contract['zero_groups']
    expected = raw_distances.copy()
    expected[groups[requested[:, 0]] == groups[requested[:, 1]]] = 0.0
    if not np.array_equal(distances, expected):
        raise AssertionError('Reloaded requested distances differ from the saved zero-policy contract.')
    exports = {}
    for policy in ['original', 'certified']:
        graph = sparse.load_npz(model_root / f'graph_{policy}.npz')
        with np.load(model_root / f'indices_{policy}.npz', allow_pickle=False) as saved:
            selected = saved['consumer_global_neighbors']
        np.savez_compressed(model_root / f'consumer_ids_{policy}.npz', input_positions=selected,
                            cell_ids=cells[selected], source_rows=rows[selected])
        with np.load(model_root / f'consumer_ids_{policy}.npz', allow_pickle=False) as restored:
            if not (np.array_equal(restored['input_positions'], selected)
                    and np.array_equal(restored['cell_ids'], cells[selected])
                    and np.array_equal(restored['source_rows'], rows[selected])):
                raise AssertionError('Saved consumer cell/source identities changed on reload.')
        exports[policy] = {'consumer_shape': list(selected.shape),
                           'cell_id_mapping_verified': True, 'source_row_mapping_verified': True,
                           'graph_shape': list(graph.shape), 'stored_edges': graph.nnz}
    passed = summary['all_certified_qualified'] and summary['all_certified_consumers_equal']
    report = {'schema_version': 1, 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'configuration': config, 'prepared_input': prepared, 'imports_relative_to_environment': imports,
              'worker_checks': process_checks, 'independent_analysis': {
                  key: value for key, value in summary.items() if key != 'artifact_sha256'},
              'policy_checks': checks, 'consumer_id_exports': exports,
              'requested_original_input_pairs': requested.tolist(), 'requested_certified_distances': distances.tolist(),
              'requested_raw_distances': raw_distances.tolist(), 'sidecar_requested_distances_passed': True,
              'complete_real_data_workflow_passed': bool(passed),
              'original_downstream_agreement': summary['all_original_consumers_equal'],
              'shared_policy_downstream_agreement': summary['all_certified_consumers_equal'],
              'timing_claim': 'This is a new reproduction check, not a replacement for any historical benchmark.'}
    (workspace / 'results/real_data_verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'complete_real_data_workflow_passed': passed,
                      'original_consumer_agreement': report['original_downstream_agreement'],
                      'shared_policy_consumer_agreement': report['shared_policy_downstream_agreement'],
                      'report': str(workspace / 'results/real_data_verification.json')}))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
