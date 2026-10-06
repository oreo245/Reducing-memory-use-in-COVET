"""Run one worker with time and memory limits, keeping its full process record."""
from pathlib import Path
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

import psutil
from common import workspace_path


def fresh_deadline(hours=48):
    return dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=hours)


def windows_awake_clock():
    """Windows boot time excluding suspend; unavailable on other platforms."""
    if os.name != 'nt':
        return None
    import ctypes
    value = ctypes.c_ulonglong()
    success = ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(value))
    return value.value / 1e7 if success else None


def hold_system_awake(enable):
    """Request idle-sleep prevention without changing the user's power settings."""
    if os.name != 'nt':
        return None
    import ctypes
    function = ctypes.windll.kernel32.SetThreadExecutionState
    function.argtypes = [ctypes.c_uint]
    function.restype = ctypes.c_uint
    return bool(function(0x80000001 if enable else 0x80000000))


def gpu_meter():
    """Report whole-device NVML memory separately from Torch allocator memory."""
    try:
        import ctypes
        library = ctypes.CDLL('nvml.dll' if os.name == 'nt' else 'libnvidia-ml.so.1')
        class Memory(ctypes.Structure):
            _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]
        library.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        library.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Memory)]
        if library.nvmlInit_v2() != 0:
            return None
        handle = ctypes.c_void_p()
        if library.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
            return None
        def read():
            value = Memory()
            return int(value.used) if library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(value)) == 0 else None
        return read
    except (OSError, AttributeError):
        return None


def run(args, tag, *, workspace=None, deadline=None, worker_seconds=1800):
    root = workspace_path() if workspace is None else Path(workspace).resolve()
    deadline = fresh_deadline() if deadline is None else deadline
    if dt.datetime.now(dt.timezone.utc) >= deadline:
        raise TimeoutError('The fresh invocation reached its overall time limit.')
    log = root / 'logs' / f'{tag}.log'
    record_path = root / 'runs' / f'{tag}.process.json'
    if log.exists() or record_path.exists():
        raise FileExistsError(f'Existing guard output is preserved: {tag}')
    env = os.environ.copy()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        env[name] = '4'
    begin = time.perf_counter()
    wall_begin = time.time()
    peak_rss = peak_private = peak_commit = 0
    private_available = commit_available = False
    reason = None
    awake_request = hold_system_awake(True)
    awake_begin = windows_awake_clock()
    meter = gpu_meter()
    gpu_start = meter() if meter else None
    gpu_peak = gpu_start
    with log.open('x', encoding='utf8') as handle:
        process = subprocess.Popen([sys.executable, *args], stdout=handle, stderr=subprocess.STDOUT,
                                   env=env, cwd=root)
        while process.poll() is None:
            try:
                parent = psutil.Process(process.pid)
                children = [parent, *parent.children(recursive=True)]
                rss = private = commit = 0
                for child in children:
                    try:
                        memory = child.memory_info()
                        rss += max(memory.rss, getattr(memory, 'peak_wset', 0))
                        if hasattr(memory, 'private') or hasattr(memory, 'pagefile'):
                            private_available = True
                            private += getattr(memory, 'private', getattr(memory, 'pagefile', 0))
                        if hasattr(memory, 'peak_pagefile'):
                            commit_available = True
                            commit += memory.peak_pagefile
                    except psutil.Error:
                        pass
                peak_rss = max(peak_rss, rss)
                peak_private = max(peak_private, private)
                peak_commit = max(peak_commit, commit)
                if meter:
                    used = meter()
                    if used is not None:
                        gpu_peak = max(gpu_peak or 0, used)
                expired = time.perf_counter() - begin > worker_seconds or dt.datetime.now(dt.timezone.utc) >= deadline
                if rss > 20 * 2**30 or private > 24 * 2**30 or expired:
                    reason = ('worker or fresh invocation time cap' if expired
                              else '20 GiB working set or 24 GiB private commitment cap')
                    for child in reversed(children):
                        try:
                            child.kill()
                        except psutil.Error:
                            pass
                    break
            except psutil.Error:
                pass
            time.sleep(.02)
        exit_code = process.wait()
    elapsed = time.perf_counter() - begin
    wall_elapsed = time.time() - wall_begin
    awake_end = windows_awake_clock()
    hold_system_awake(False)
    awake_elapsed = (awake_end - awake_begin if awake_begin is not None and awake_end is not None else None)
    # On Linux, monotonic time excludes suspend; compare it with wall time.
    suspended = max(0., elapsed - awake_elapsed) if awake_elapsed is not None else max(0., wall_elapsed - elapsed)
    result = {'command': [sys.executable, *args], 'tag': tag, 'exit_code': exit_code,
              'process_wall_seconds': elapsed, 'peak_rss_bytes': peak_rss,
              'peak_private_bytes': peak_private if private_available else None,
              'peak_windows_pagefile_commit_bytes': peak_commit if commit_available else None,
              'gpu_device_used_before_bytes': gpu_start, 'gpu_device_peak_used_bytes': gpu_peak,
              'gpu_memory_attribution': 'NVML whole device, including context and other graphics. Torch allocated/reserved memory is reported by the worker.',
              'cap_reason': reason, 'poll_seconds': .02, 'log': str(log),
              'cache': 'warm/unspecified OS cache; fresh process',
              'idle_sleep_prevention_request_succeeded': awake_request,
              'system_awake_elapsed_seconds': awake_elapsed,
              'estimated_system_suspend_seconds': suspended,
              'timing_valid_no_detected_suspend': suspended < 2,
              'suspend_detection': 'Windows unbiased boot clock' if awake_elapsed is not None else 'wall-clock minus monotonic elapsed; clock changes can also invalidate timing',
              'worker_time_cap_seconds': worker_seconds, 'invocation_deadline_utc': deadline.isoformat(),
              'private_memory_note': 'Windows private/pagefile fields are unavailable on some platforms; missing values are null, not zero.'}
    record_path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('args', nargs=argparse.REMAINDER)
    parsed = parser.parse_args()
    sys.exit(run(parsed.args, parsed.tag)['exit_code'])
