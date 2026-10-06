"""Prepare the archived boundaries from explicit H5ADs or verified arrays."""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import json
import shutil

import h5py
import numpy as np
from common import workspace_path

PACKAGE = Path(__file__).resolve().parents[1]
BOUNDARIES = {
    'merfish': ('second_input', 'merfish_input_manifest.json'),
    'xenium': ('xenium_scaling', 'xenium_input_manifest.json'),
}


def checksum(path, algorithm='sha256'):
    value = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def identity(path):
    return {'bytes': path.stat().st_size, 'sha256': checksum(path)}


def array_identity(values):
    values = np.ascontiguousarray(values)
    return {'shape': list(values.shape), 'dtype': str(values.dtype),
            'sha256_contiguous_bytes': hashlib.sha256(values.tobytes()).hexdigest()}


def h5_column(node):
    if isinstance(node, h5py.Dataset):
        if 'categories' in node.attrs:
            return h5_column(node.file[node.attrs['categories']])[node[:]]
        values = node.asstr()[:] if node.dtype.kind in 'OS' else node[:]
        return np.asarray(values, dtype=str) if values.dtype.kind in 'OSU' else values
    codes = node['codes'][:]
    if np.any(codes < 0):
        raise ValueError('Missing categorical values need an explicit handling rule.')
    return h5_column(node['categories'])[codes]


def boundary(platform, section='mouse2_slice99'):
    if platform == 'merfish' and section == 'mouse1_slice1':
        return 'original_merfish', 'merfish_mouse1_slice1_boundary.json'
    return BOUNDARIES[platform]


def read_manifest(platform, section='mouse2_slice99'):
    name = boundary(platform, section)[1]
    return json.loads((PACKAGE / 'data/provenance' / name).read_text(encoding='utf8'))


def verify_boundary(directory, archived):
    # NPY bytes are stable here; NPZ containers can differ by compression version.
    if identity(directory / 'X.npy') != archived['files']['X.npy']:
        raise ValueError('Expression NPY checksum differs from the measured input boundary.')
    with np.load(directory / 'metadata.npz', allow_pickle=False) as metadata:
        expected = archived['metadata_arrays']
        if set(metadata.files) != set(expected):
            raise ValueError('Prepared metadata keys differ from the archived boundary.')
        for key, required in expected.items():
            if array_identity(metadata[key]) != required:
                raise ValueError(f'Metadata values, order, or dtype changed: {key}')
        if not np.isfinite(metadata['coords']).all():
            raise ValueError('Coordinates must be finite.')
    expression = np.load(directory / 'X.npy', mmap_mode='r', allow_pickle=False)
    if list(expression.shape) != archived['expression']['shape']:
        raise ValueError('Prepared expression shape changed.')
    if not np.isfinite(expression).all() or expression.min() < 0:
        raise ValueError('Expected finite nonnegative source expression.')
    files = {name: identity(directory / name) for name in ['X.npy', 'metadata.npz']}
    return files


def verify_prepared_files(directory):
    manifest = json.loads((directory / 'prepared_manifest.json').read_text(encoding='utf8'))
    for name, expected in manifest['prepared_files'].items():
        if identity(directory / name) != expected:
            raise ValueError(f'Prepared input changed after verification: {name}')
    return manifest


def extract_merfish(source, out, archived, section='mouse2_slice99'):
    expected = archived['source']['recorded_identity']
    if identity(source) != expected:
        raise ValueError('MERFISH source does not match the recorded complete-source SHA256.')
    with h5py.File(source, 'r') as data:
        if not isinstance(data['X'], h5py.Dataset) or data['X'].shape != (276556, 254):
            raise ValueError('Expected the recorded dense MERFISH X matrix.')
        batches = h5_column(data['obs/batch'])
        rows = np.flatnonzero(batches == section).astype(np.int64)
        expected_cells = archived['expression']['shape'][0]
        if len(rows) != expected_cells:
            raise ValueError(f'The complete {section} selection must contain {expected_cells} cells.')
        expression = data['X'][rows, :]
        metadata = {'genes': h5_column(data['var/_index']),
                    'hvg': h5_column(data['var/highly_variable']).astype(bool),
                    'coords': data['obsm/spatial'][rows], 'batches': batches[rows],
                    'source_rows': rows, 'cell_ids': h5_column(data['obs/_index'])[rows]}
        extra_fields = ([('sample_id', 'sample_ids'), ('slice_id', 'slice_ids'), ('fovID', 'fov_ids')]
                        if section == 'mouse2_slice99' else [])
        for field, key in extra_fields:
            if field in data['obs']:
                metadata[key] = h5_column(data['obs'][field])[rows]
    np.save(out / 'X.npy', expression)
    np.savez_compressed(out / 'metadata.npz', **metadata)
    return {'mode': 'complete locally supplied H5AD', 'source_identity': expected,
            'selected_section': section, 'complete_selected_cells': len(rows),
            'full_source_sha256_verified': True}


def extract_xenium(source, out, archived):
    expected_size = archived['source']['reported_whole_file_bytes']
    expected_md5 = archived['source']['published_whole_file_md5'].removeprefix('md5:')
    if source.stat().st_size != expected_size or checksum(source, 'md5') != expected_md5:
        raise ValueError('Xenium source differs from the published file size/MD5.')
    with h5py.File(source, 'r') as data:
        if not isinstance(data['X'], h5py.Dataset) or data['X'].shape != (74132, 243):
            raise ValueError('Expected the recorded dense Xenium X matrix.')
        expression = data['X'][:]
        metadata = {'coords': data['obsm/spatial'][:],
                    'genes': h5_column(data['var/_index']),
                    'cell_ids': h5_column(data['obs/_index']),
                    'types': h5_column(data['obs/cell_type']),
                    'batches': np.repeat('single_source_scope', len(expression)),
                    'hvg': data['var/highly_variable'][:],
                    'source_rows': np.arange(len(expression), dtype=np.int64)}
    np.save(out / 'X.npy', expression)
    np.savez_compressed(out / 'metadata.npz', **metadata)
    return {'mode': 'complete locally supplied H5AD', 'source_bytes': source.stat().st_size,
            'published_whole_file_md5_verified_this_preparation': expected_md5,
            'historical_whole_file_md5_was_verified': False}


def prepare(platform, workspace, source=None, prepared=None, section='mouse2_slice99'):
    directory, manifest_name = boundary(platform, section)
    out = workspace / 'data' / directory
    if out.exists():
        raise FileExistsError(f'Existing prepared input is preserved: {out}')
    archived = read_manifest(platform, section)
    out.mkdir()
    try:
        if prepared is not None:
            verify_boundary(prepared, archived)
            for name in ['X.npy', 'metadata.npz']:
                shutil.copy2(prepared / name, out / name)
            source_record = {'mode': 'verified prepared boundary', 'whole_source_reverified': False}
        elif platform == 'merfish':
            source_record = extract_merfish(source, out, archived, section)
        else:
            source_record = extract_xenium(source, out, archived)
        files = verify_boundary(out, archived)
        result = {'platform': platform, 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                  'prepared_files': files, 'source_verification': source_record,
                  'archived_boundary_manifest_sha256': checksum(PACKAGE / 'data/provenance' / manifest_name),
                  'expression_npy_archive_identical': True,
                  'metadata_arrays_archive_identical': True,
                  'metadata_npz_archive_identical': files['metadata.npz'] == archived['files']['metadata.npz'],
                  'container_note': 'A different NPZ checksum is acceptable only when every archived metadata array, dtype, shape, and order agrees exactly.',
                  'preprocessing': 'Workers select frozen rows/genes, cast X to float64, and apply np.log1p once; no normalization or HVG refit.'}
        (out / 'prepared_manifest.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    except Exception as error:
        (out / 'preparation_error.json').write_text(json.dumps({'error': f'{type(error).__name__}: {error}'}, indent=2)+'\n')
        raise
    print(json.dumps({'platform': platform, 'prepared': str(out), 'verified': True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--platform', choices=['merfish', 'xenium', 'both'], default='both')
    parser.add_argument('--merfish-h5ad', type=Path)
    parser.add_argument('--xenium-h5ad', type=Path)
    parser.add_argument('--prepared-merfish', type=Path)
    parser.add_argument('--prepared-xenium', type=Path)
    parser.add_argument('--merfish-section', choices=['mouse2_slice99', 'mouse1_slice1'],
                        default='mouse2_slice99',
                        help='Complete MERFISH section; the scaling-phase fallback stays the default.')
    args = parser.parse_args()
    selected = ['merfish', 'xenium'] if args.platform == 'both' else [args.platform]
    for platform in selected:
        source = getattr(args, platform + '_h5ad')
        prepared = getattr(args, 'prepared_' + platform)
        if (source is None) == (prepared is None):
            parser.error(f'Provide exactly one --{platform}-h5ad or --prepared-{platform}.')
        if source is not None and not source.is_file():
            parser.error(f'Missing source file: {source}')
        if prepared is not None and not prepared.is_dir():
            parser.error(f'Missing prepared boundary: {prepared}')
    workspace = workspace_path()
    for platform in selected:
        prepare(platform, workspace, getattr(args, platform + '_h5ad'),
                getattr(args, 'prepared_' + platform), args.merfish_section)


if __name__ == '__main__':
    main()
