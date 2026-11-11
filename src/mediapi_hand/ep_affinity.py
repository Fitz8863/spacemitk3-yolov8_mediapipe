"""Observe only this process's native A100 worker threads, never change masks."""
import os
from pathlib import Path


def worker_snapshot():
    result = {}
    for task in Path('/proc/self/task').iterdir():
        try:
            tid = int(task.name)
            allowed = sorted(os.sched_getaffinity(tid))
            if len(allowed) != 1 or allowed[0] not in range(8, 16):
                continue
            raw = (task/'stat').read_text()
            fields = raw[raw.rfind(')')+2:].split()
            result[tid] = dict(ticks=int(fields[11])+int(fields[12]),
                               starttime=int(fields[19]), cpu=allowed[0])
        except (FileNotFoundError, ProcessLookupError):
            pass
    return result


def compare_workers(before, after, requested):
    active = []
    for tid, row in after.items():
        old = before.get(tid)
        if old is None or old['starttime'] != row['starttime']:
            continue
        ticks = row['ticks']-old['ticks']
        if ticks > 0:
            active.append(dict(tid=tid, linux_cpu=row['cpu'], cpu_ticks=ticks))
    observed = sorted({row['linux_cpu'] for row in active})
    if observed != sorted(requested):
        raise RuntimeError(f'EP绑核未验证通过：请求{requested}，实际活跃核{observed}；已停止启动')
    return dict(verified=True, observed_cpus=observed, workers=active)
