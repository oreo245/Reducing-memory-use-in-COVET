"""Paths and small helpers shared by reproduction scripts."""
from pathlib import Path
import argparse
import json
import sys

def load_prior():
    from covet_compact.prism import load_prior as loader
    return loader()


def workspace_path():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--workspace', type=Path)
    args, _ = parser.parse_known_args()
    if args.workspace is None:
        if '-h' in sys.argv or '--help' in sys.argv:
            return Path.cwd()
        raise ValueError('Pass --workspace for prepared inputs and generated results.')
    root = args.workspace.resolve()
    if not (root / 'workspace_manifest.json').is_file():
        raise ValueError('Initialize this workspace with scripts/setup_workspace.py first.')
    return root


def current_affinity(process):
    try:
        return process.cpu_affinity()
    except (AttributeError, OSError, NotImplementedError):
        return None


def limit_cpu_affinity(process, threads):
    current = current_affinity(process)
    if current is not None:
        try:
            process.cpu_affinity(current[:threads])
        except (AttributeError, OSError, NotImplementedError):
            pass


def sync(device):
    if str(device).startswith('cuda'):
        import torch
        torch.cuda.synchronize()


def serializable(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, indent=2, default=serializable), encoding='utf8')
