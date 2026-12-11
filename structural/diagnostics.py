"""Explicit diagnostic calls only; no changes to detector inputs or outputs.

SPDX-License-Identifier: AGPL-3.0-or-later
"""
import cProfile
import gc
from pathlib import Path
import pstats
from time import perf_counter, thread_time

from .cpu_profile import CPUProbe


def observe(function, *args, probe_factory=CPUProbe, **kwargs):
    try:
        probe = probe_factory().start()
    except Exception:
        probe = None
    thread_started = thread_time()
    profile = cProfile.Profile()
    pauses = []
    active = None

    def collection(phase, info):
        nonlocal active
        if phase == 'start':
            active = perf_counter()
        elif phase == 'stop' and active is not None:
            pauses.append(max(0, perf_counter() - active))
            active = None

    gc.callbacks.append(collection)
    try:
        result = profile.runcall(function, *args, **kwargs)
    finally:
        profile.disable()
        if collection in gc.callbacks:
            gc.callbacks.remove(collection)
    try:
        measurements = probe.finish() if probe is not None else dict(available=False)
    except Exception:
        measurements = dict(available=False)
    measurements['thread_cpu_seconds'] = max(0, thread_time() - thread_started)
    stats = pstats.Stats(profile).stats
    hottest = sorted(stats.items(), key=lambda row: row[1][3], reverse=True)[:25]
    functions = [dict(file=Path(key[0]).name, line=key[1], function=key[2],
                      calls=value[1], self_seconds=value[2], cumulative_seconds=value[3])
                 for key, value in hottest]
    return result, dict(resources=measurements, functions=functions,
                        gc_collections=len(pauses), gc_pause_seconds=sum(pauses))
