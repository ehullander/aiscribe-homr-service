import io
import threading
import time
import unittest
from unittest.mock import patch
from structural.slow_call import watch_slow_call


class SlowCallTests(unittest.TestCase):
    def test_fast_call_is_silent_and_preserves_value(self):
        stream = io.StringIO()
        with patch('structural.slow_call.faulthandler.dump_traceback') as dump:
            with watch_slow_call('test', {'job_id': 'test-job'}, after=1, stream=stream):
                value = object()
            dump.assert_not_called()
        self.assertIsNotNone(value)
        self.assertEqual(stream.getvalue(), '')

    def test_slow_call_logs_context_and_repeats_then_stops(self):
        stream = io.StringIO()
        second = threading.Event()
        calls = []
        def dump(**kwargs):
            calls.append(kwargs)
            if len(calls) == 2: second.set()
        with patch('structural.slow_call.faulthandler.dump_traceback', side_effect=dump):
            with watch_slow_call('test', {'job_id': 'test-job'}, after=.005, stream=stream):
                self.assertTrue(second.wait(1))
            count = len(calls)
            time.sleep(.015)
            self.assertEqual(count, len(calls))
        self.assertIn('test-job', stream.getvalue())
        self.assertTrue(all(c['all_threads'] for c in calls))

    def test_observer_only_dumps_stacks_with_the_gil(self):
        reported = threading.Event()
        with patch('structural.slow_call.faulthandler.dump_traceback_later') as native, \
             patch('structural.slow_call.faulthandler.cancel_dump_traceback_later') as cancel, \
             patch('structural.slow_call.faulthandler.dump_traceback',
                   side_effect=lambda **kw: reported.set()):
            with self.assertRaisesRegex(ValueError, 'original'):
                with watch_slow_call('test', {}, after=.005, stream=io.StringIO()):
                    self.assertTrue(reported.wait(1))
                    raise ValueError('original')
            native.assert_not_called()
            cancel.assert_not_called()

    def test_exception_is_preserved_and_observer_stops(self):
        stream = io.StringIO()
        with patch('structural.slow_call.faulthandler.dump_traceback') as dump:
            with self.assertRaisesRegex(ValueError, 'original'):
                with watch_slow_call('test', {}, after=1, stream=stream):
                    raise ValueError('original')
            dump.assert_not_called()

    def test_logging_and_thread_failure_cannot_fail_inference(self):
        with patch('structural.slow_call.Thread.start', side_effect=RuntimeError('unavailable')):
            with watch_slow_call('test', {}, stream=io.StringIO()):
                pass
        with patch('structural.slow_call.faulthandler.dump_traceback', side_effect=OSError('closed')):
            with watch_slow_call('test', {}, after=.001, stream=io.StringIO()):
                time.sleep(.01)


if __name__ == '__main__': unittest.main()
