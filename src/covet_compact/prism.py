"""Load the bundled PRISM prior without importing its training package."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def resolve_covet_batch_key(prior, reference, batch_key, k_spatial,
                            fallback_to_global=True):
    """Resolve spatial batches, including the non-self kNN boundary.

    The pinned resolver handles batches smaller than k but accepts exactly
    k cells, which cannot supply k non-self neighbors. Preserve its existing
    behavior and apply the same fallback/refusal at that boundary too.
    """
    resolved = prior._resolve_batch_key_for_covet(
        reference, batch_key, k_spatial, fallback_to_global
    )
    if resolved != -1:
        minimum = int(reference.obs[resolved].value_counts().min())
        if minimum <= k_spatial:
            message = (
                f"Each spatial batch needs more than k_spatial={k_spatial} cells "
                f"to exclude self; minimum batch size is {minimum}."
            )
            if not fallback_to_global:
                raise ValueError(message)
            print(f"[COVET] {message}")
            print("[COVET] Falling back to global spatial kNN: batch_key = -1.")
            return -1
    return resolved


@lru_cache(maxsize=1)
def load_prior() -> ModuleType:
    """Return the pinned, unchanged prior.py bundled in this installation.

    PRISM's dependencies are imported when this function is called. The
    module path comes from the installed package, independent of the cwd.
    """
    source = Path(__file__).resolve().parent / "_vendor" / "prism" / "prior.py"
    name = "covet_compact._prism_prior"
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the bundled PRISM prior: {source}")
    module = importlib.util.module_from_spec(spec)
    # Dataclass definitions need their module registered while it is loaded.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
