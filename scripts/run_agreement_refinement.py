"""Refine observed whole-Xenium disagreements with an all-candidate CPU oracle.

Reads the six archived CUDA selector graphs and five released G64 replays.
Only new output paths are written.
The correction is explicitly limited to rows where those saved graphs differ in
support or actual downstream donors; agreement elsewhere is not a full oracle.
Original measurements and default graph construction are unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np
import psutil
from scipy import sparse
from sklearn.neighbors import kneighbors_graph
from threadpoolctl import threadpool_limits
import torch

from covet_compact.core import global_statistics
from covet_compact.prism import load_prior
from covet_compact.refinement import refine_neighbor_rows


def awake_seconds():
    if os.name == 'nt':
        import ctypes
        value = ctypes.c_ulonglong()
        if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(value)):
            raise OSError('Windows unbiased timer failed')
        return value.value * 1e-7
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            result.update(block)
    return result.hexdigest()


def consume(prior, graph, observed, device):
    local, ids = prior.prepare_similarity_subset(graph, observed, 5, device=device, verbose=False)
    result = ids[local].cpu().numpy()
    if device == 'cuda':
        torch.cuda.synchronize()
    return result


def differences(left, right, a, b):
    if not np.array_equal(left.indptr, right.indptr):
        raise ValueError('The compared graphs must have the same stored row degrees')
    support_rows = []
    for row in range(left.shape[0]):
        lo, hi = left.indptr[row:row + 2]
        if not np.array_equal(np.sort(left.indices[lo:hi]), np.sort(right.indices[lo:hi])):
            support_rows.append(row)
    ordered = np.any(a != b, axis=1)
    membership = np.any(np.sort(a, axis=1) != np.sort(b, axis=1), axis=1)
    return {'support_differing_query_ids': support_rows,
            'consumer_order_differing_query_ids': np.flatnonzero(ordered).tolist(),
            'consumer_membership_differing_query_ids': np.flatnonzero(membership).tolist()}


def copy_replacements(original, canonical, rows):
    """Apply independently computed row replacements to another graph unchanged elsewhere."""
    if not np.array_equal(original.indptr, canonical.indptr):
        raise ValueError('Refinement must retain each original row degree')
    result = sparse.csr_matrix((original.data.astype(np.float64, copy=True),
                               original.indices.copy(), original.indptr.copy()),
                              shape=original.shape, copy=False)
    selected = np.zeros(original.shape[0], dtype=bool)
    selected[rows] = True
    for row in rows:
        lo, hi = original.indptr[row:row + 2]
        result.indices[lo:hi] = canonical.indices[lo:hi]
        result.data[lo:hi] = canonical.data[lo:hi]
    result.has_sorted_indices = False
    result.has_canonical_format = False
    untouched_entries = np.repeat(~selected, np.diff(original.indptr))
    assert np.array_equal(result.indices[untouched_entries], original.indices[untouched_entries])
    assert np.array_equal(result.data[untouched_entries], original.data[untouched_entries].astype(np.float64))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New external output directory')
    parser.add_argument('--consumer-device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--database-chunk', type=int, default=64)
    args = parser.parse_args()
    archive, output = args.archive.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    try:
        process.cpu_affinity(process.cpu_affinity()[:4])
    except (AttributeError, OSError, NotImplementedError):
        pass
    torch.set_num_threads(4)
    if args.consumer_device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA consumer requested but unavailable')
    prior = load_prior()
    raw = np.load(archive/'data/xenium_scaling/X.npy', mmap_mode='r')
    source_rows = np.load(archive/'settings/selections/xenium_rows_n74132.npy')
    observed = np.load(archive/'settings/selections/second_xenium_g064_observed_ids.npy')
    with np.load(archive/'data/xenium_scaling/metadata.npz') as bundle:
        coords, batches = bundle['coords'][source_rows], bundle['batches'][source_rows]
    neighbors = np.empty((len(source_rows), 6), dtype=np.int64)
    for batch in np.unique(batches):
        ids = np.flatnonzero(batches == batch)
        graph = kneighbors_graph(coords[ids], n_neighbors=6, mode='connectivity', n_jobs=4).tocoo()
        neighbors[ids] = ids[graph.col.reshape(len(ids), 6)]
    report = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'New targeted all-candidate float64 SVD refinement of previously differing CUDA graph rows; no full timing rerun or all-row numerical oracle.',
        'policy': 'Independent original-expression float64 roots, exact covariance certificates, raw distance then reference-ID ordering, float64 CSR weights; no tolerance buckets.',
        'consumer_device': args.consumer_device,
        'refiner_sha256': digest(Path(__import__('covet_compact.refinement', fromlist=['']).__file__)),
        'runner_sha256': digest(__file__),
        'packages': {key: importlib.metadata.version(key) for key in ['numpy','scipy','torch','scikit-learn']},
        'prepared_input_sha256': {name: digest(archive/'data/xenium_scaling'/name) for name in ['X.npy','metadata.npz']},
        'panels': {},
        'limits': ['Only rows with observed support or consumer disagreement across these saved methods are refined.',
                   'Unchanged graph weights retain their original float32 precision, promoted exactly to float64.',
                   'All-candidate scans certify the numerical refinement of selected rows, not mathematical top-k on unexamined rows.',
                   'The shared oracle correction is an opt-in postprocess; backend agreement afterward is not independent native-arithmetic equivalence.',
                   'Reported CPU refinement/consumer costs are additional single observations and are not substituted into earlier CUDA timing tables.']}
    with threadpool_limits(limits=4):
        for g in (64, 243):
            print(json.dumps({'stage':'load_panel', 'g':g}), flush=True)
            genes = np.load(archive/f'settings/selections/xenium_genes_g{g:03d}.npy')
            expression = np.log1p(np.asarray(raw[np.ix_(source_rows, genes)], dtype=np.float64))
            mean, alpha = global_statistics(expression, neighbors, chunk_size=64)
            source, consumers, receipts = {}, {}, {}
            for mode in ('dense','compact','auto'):
                directory = archive/'selection_runs'/f'second_xenium_g064__g{g}__{mode}__float32__cuda__r0'
                receipt = json.loads((directory/'result.json').read_text())
                assert hashlib.sha256(expression.tobytes()).hexdigest() == receipt['input_identity']['expression_sha256_contiguous_bytes']
                for key, values in [('spatial_coordinates_sha256_contiguous_bytes',coords),
                                    ('batch_labels_sha256_contiguous_bytes',np.asarray(batches,dtype=str)),
                                    ('observed_ids_sha256_contiguous_bytes',observed)]:
                    assert hashlib.sha256(values.tobytes()).hexdigest() == receipt['input_identity'][key]
                assert receipt['execution_context']['construction_chunk'] == 64
                source[mode] = sparse.load_npz(directory/'graph.npz').tocsr()
                consumers[mode] = np.load(directory/'consumer.npy')
                receipts[mode] = {name: digest(directory/name) for name in ['result.json','graph.npz','consumer.npy']}
                assert np.array_equal(consume(prior, source[mode], observed, 'cpu'), consumers[mode])
            original_statistics = {}
            if g == 64:
                for family, device in [('packed','cuda'),('factor64','cuda'),('factor32','cuda'),
                                       ('packed_sklearn','cpu'),('factor64','cpu')]:
                    mode = f'released_{family}_{device}'
                    directory = archive/'runs'/f'second_xenium_g064__{family}__{device}__r0'
                    with np.load(directory/'contract.npz') as contract:
                        assert np.array_equal(contract['spatial_neighbors'],neighbors)
                        assert np.allclose(contract['mean'],mean,rtol=1e-12,atol=1e-14)
                        assert np.isclose(contract['alpha'],alpha,rtol=1e-12,atol=1e-14)
                        original_statistics[mode] = {'original_alpha':float(contract['alpha']),
                            'alpha_difference_from_refinement':float(contract['alpha'])-alpha,
                            'mean_max_absolute_difference':float(np.max(np.abs(contract['mean']-mean)))}
                    with np.load(directory/'indices_certified.npz') as bundle:
                        assert np.array_equal(bundle['observed_target_ids'],observed)
                        consumers[mode] = bundle['consumer_global_neighbors'].copy()
                    source[mode] = sparse.load_npz(directory/'graph_certified.npz').tocsr()
                    receipts[mode] = {name:digest(directory/name) for name in
                        ['result.json','contract.npz','graph_certified.npz','indices_certified.npz']}
                    assert np.array_equal(consume(prior,source[mode],observed,'cpu'),consumers[mode])
            methods = tuple(source)
            before = {mode: differences(source['dense'], source[mode], consumers['dense'], consumers[mode]) for mode in methods if mode != 'dense'}
            query_ids = sorted({row for item in before.values() for rows in item.values() for row in rows})
            print(json.dumps({'stage':'all_candidate_refinement','g':g,'query_ids':query_ids,'n_candidates':len(expression)}), flush=True)
            awake_start = awake_seconds()
            started = time.perf_counter()
            canonical, info = refine_neighbor_rows(expression, neighbors, mean, alpha,
                source['dense'], query_ids, database_chunk=args.database_chunk)
            refinement_seconds = time.perf_counter()-started
            awake_elapsed = awake_seconds()-awake_start
            timing_valid = abs(refinement_seconds-awake_elapsed) <= max(2., .02*refinement_seconds)
            output_panel = output/f'g{g}'
            output_panel.mkdir()
            refined, after_consumers, roundtrip = {}, {}, {}
            for mode in methods:
                refined[mode] = copy_replacements(source[mode], canonical, query_ids)
                path = output_panel/f'{mode}_refined.npz'
                sparse.save_npz(path, refined[mode])
                replay = sparse.load_npz(path)
                assert replay.dtype == np.float64
                assert all(np.array_equal(getattr(replay,k),getattr(refined[mode],k)) for k in ['indptr','indices','data'])
                after_consumers[mode] = consume(prior, replay, observed, args.consumer_device)
                if args.consumer_device=='cuda':
                    assert np.array_equal(after_consumers[mode], consume(prior, replay, observed, 'cpu'))
                np.save(output_panel/f'{mode}_consumer.npy', after_consumers[mode], allow_pickle=False)
                roundtrip[mode] = {'csr_exact':True,'saved_graph_sha256':digest(path),
                                  'consumer_sha256':digest(output_panel/f'{mode}_consumer.npy')}
            after = {mode: differences(refined['dense'], refined[mode], after_consumers['dense'], after_consumers[mode]) for mode in methods if mode != 'dense'}
            all_equal = all(not rows for item in after.values() for rows in item.values())
            oracle_support = {}
            for mode in methods:
                oracle_support[mode] = sum(not np.array_equal(np.sort(source[mode].getrow(row).indices), np.sort(refined[mode].getrow(row).indices)) for row in query_ids)
            report['panels'][str(g)] = {'n':len(expression),'g':g,'refined_query_ids':query_ids,
                'methods':list(methods),'shared_statistics_chunk_size':64,'refinement_alpha':alpha,
                'released_original_statistics':original_statistics,
                'all_candidate_pairs_checked':len(query_ids)*(len(expression)-1),'refinement_seconds':refinement_seconds,
                'refinement_awake_seconds':awake_elapsed,'timing_valid_no_detected_suspend':timing_valid,
                'refinement':info,'before':before,'after':after,'all_methods_exact_support_and_ordered_consumers_after':all_equal,
                'rows_with_retained_support_changed_by_method':oracle_support,'raw_artifact_sha256':receipts,'outputs':roundtrip}
            print(json.dumps({'stage':'panel_done','g':g,'refinement_seconds':refinement_seconds,'all_methods_agree':all_equal}),flush=True)
    report['all_checks_passed'] = all(x['all_methods_exact_support_and_ordered_consumers_after'] for x in report['panels'].values())
    (output/'refinement_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'all_checks_passed':report['all_checks_passed']}),flush=True)
    return 0 if report['all_checks_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
