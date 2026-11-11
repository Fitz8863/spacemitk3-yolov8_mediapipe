"""Per-thread CPU affinity helpers; never change the process or EP workers."""
import os
import threading


def bind_x100(enabled=True):
    result = dict(native_id=threading.get_native_id(), requested_cpus=list(range(8)),
                  applied=False, allowed_cpus=[], error=None)
    if not hasattr(os, 'sched_getaffinity'):
        result['error'] = 'thread affinity unsupported'
        return result
    allowed = set(os.sched_getaffinity(0))
    result['allowed_cpus'] = sorted(allowed)
    if not enabled:
        return result
    cpus = allowed.intersection(range(8))
    if not cpus:
        result['error'] = 'X100 CPUs 0..7 unavailable in current affinity mask'
        return result
    try:
        os.sched_setaffinity(0, cpus)
        result['allowed_cpus'] = sorted(os.sched_getaffinity(0))
        result['applied'] = True
    except OSError as exc:
        result['error'] = str(exc)
    return result
