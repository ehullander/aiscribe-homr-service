# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dump thread stacks only for slow calls, without changing their results."""
from contextlib import contextmanager
import faulthandler
import json
import sys
from threading import Event, Thread


@contextmanager
def watch_slow_call(stage, details, *, after=8.0, stream=None):
    stream = sys.stderr if stream is None else stream
    done = Event()

    def observe():
        while not done.wait(after):
            try:
                stream.write(json.dumps(dict(event='slow_call_stack', stage=stage,
                                             after_seconds=after, **details))+'\n')
                stream.flush()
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
