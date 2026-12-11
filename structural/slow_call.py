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
    native_timer = False
    # One inference runs per process. The native watchdog remains effective
    # even when a C extension holds the GIL and the Python observer cannot run.
    try:
        faulthandler.dump_traceback_later(after, repeat=True, file=stream)
        native_timer = True
    except Exception:
        pass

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
        if native_timer:
            try:
                faulthandler.cancel_dump_traceback_later()
            except Exception:
                pass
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
