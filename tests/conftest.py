"""Keep CPU tests small without modifying packaged result tables."""
import pytest


@pytest.fixture(scope='session', autouse=True)
def bounded_cpu_runtime():
    import psutil
    import torch
    from threadpoolctl import threadpool_limits

    process = psutil.Process()
    try:
        affinity = process.cpu_affinity()
        process.cpu_affinity(affinity[:4])
    except (AttributeError, OSError, NotImplementedError):
        affinity = None
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        yield
    torch.set_num_threads(previous_threads)
    if affinity is not None:
        process.cpu_affinity(affinity)


@pytest.fixture
def observe():
    # Historical tests use this to capture values; assertions remain unchanged.
    return lambda **values: None
