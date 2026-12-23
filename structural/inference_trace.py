"""Observe tensor shapes and time without changing ONNX inputs or outputs.

SPDX-License-Identifier: AGPL-3.0-or-later
"""
from time import perf_counter


class ObservedSession:
    def __init__(self, session, clock=perf_counter):
        self.session = session
        self.clock = clock
        self.seen = set()
        self.calls = []

    def begin_request(self):
        self.calls = []

    def run(self, names, inputs):
        return self._observe(inputs, lambda: self.session.run(names, inputs))

    def run_into(self, inputs, shape, slot):
        from .shared_decoder import run_into
        return self._observe(inputs, lambda: run_into(self.session, inputs, shape, slot))

    def _observe(self, inputs, run):
        shapes = tuple((name, tuple(value.shape), str(value.dtype))
                       for name, value in sorted(inputs.items()))
        seen_before = shapes in self.seen
        started = self.clock()
        output = run()
        elapsed = self.clock() - started
        self.seen.add(shapes)
        self.calls.append(dict(inputs=[dict(name=name, shape=list(shape), dtype=dtype)
                                      for name, shape, dtype in shapes],
                               seen_before=seen_before, seconds=elapsed))
        return output
