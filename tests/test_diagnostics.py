import gc
import unittest
from structural.diagnostics import observe


class Probe:
    def start(self):return self
    def finish(self):return dict(wall_seconds=1,process_cpu_seconds=.5)


class DiagnosticTests(unittest.TestCase):
    def test_preserves_result_and_restores_gc_callbacks(self):
        callbacks=list(gc.callbacks)
        expected=object()
        def function():
            gc.collect()
            return expected
        result,details=observe(function,probe_factory=Probe)
        self.assertIs(result,expected)
        self.assertEqual(gc.callbacks,callbacks)
        self.assertEqual(details['resources']['process_cpu_seconds'],.5)
        self.assertGreaterEqual(details['gc_collections'],1)
        self.assertLessEqual(len(details['functions']),25)
        self.assertTrue(any(row['function']=='function' for row in details['functions']))

    def test_preserves_failure_and_restores_gc_callbacks(self):
        callbacks=list(gc.callbacks)
        def function():raise ValueError('No geometry')
        with self.assertRaisesRegex(ValueError,'No geometry'):
            observe(function,probe_factory=Probe)
        self.assertEqual(gc.callbacks,callbacks)

    def test_resource_probe_failure_does_not_fail_successful_detection(self):
        class FailedProbe:
            def start(self):raise OSError('No counters')
        result,details=observe(lambda:42,probe_factory=FailedProbe)
        self.assertEqual(result,42)
        self.assertFalse(details['resources']['available'])
