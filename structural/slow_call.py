# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dump thread stacks only for slow calls, without changing their results."""
from contextlib import contextmanager
import faulthandler
import json
import sys
from time import monotonic
from threading import Event, Thread


@contextmanager
def watch_slow_call(stage, details, *, after=8.0, stream=None):
    stream = sys.stderr if stream is None else stream
    done = Event()
    reported = Event()
    started_at = monotonic()
    # Keep a single Python observer. A native timer can walk frames while
    # other threads change them, or while this observer is dumping (#1508).
    # If a C call holds the GIL, log its elapsed time when it returns.

    def observe():
        while not done.wait(after):
            try:
                stream.write(json.dumps(dict(event='slow_call_stack', stage=stage,
                                             after_seconds=after, **details))+'\n')
                stream.flush()
                reported.set()
                faulthandler.dump_traceback(file=stream, all_threads=True)
            except Exception:
                return  # Diagnostics must not interfere with inference.

    thread = Thread(target=observe, name='slow-call-watchdog', daemon=True)
    started = False
    try:
        try:
            thread.start()
            started = True
        except RuntimeError:
            pass
        yield
    finally:
        done.set()
        if started:
            thread.join(timeout=0.05)
        if monotonic()-started_at >= after and not reported.is_set():
            try:
                stream.write(json.dumps(dict(event="slow_call_context",stage=stage,
                    elapsed_seconds=monotonic()-started_at,**details))+"\n")
                stream.flush()
            except Exception:
                pass
