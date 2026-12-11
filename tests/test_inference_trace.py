import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from structural.inference_trace import ObservedSession


class InferenceTraceTests(unittest.TestCase):
    def test_preserves_inputs_outputs_and_tracks_session_shapes_across_requests(self):
        output = object()
        session = Mock()
        session.run.return_value = output
        clock = iter([1, 1.25, 3, 3.5, 4, 4.1]).__next__
        observed = ObservedSession(session, clock)
        batch = SimpleNamespace(shape=(12, 3, 320, 320), dtype='float32')
        inputs = {'input': batch}
        names = ['output']
        self.assertIs(observed.run(names, inputs), output)
        self.assertIs(session.run.call_args.args[0], names)
        self.assertIs(session.run.call_args.args[1], inputs)
        self.assertFalse(observed.calls[0]['seen_before'])
        self.assertEqual(observed.calls[0]['seconds'], .25)
        observed.begin_request()
        self.assertEqual(observed.calls, [])
        observed.run(names, inputs)
        self.assertTrue(observed.calls[0]['seen_before'])
        observed.run(names, {'input': SimpleNamespace(shape=(16, 3, 320, 320), dtype='float32')})
        self.assertFalse(observed.calls[1]['seen_before'])

    def test_failed_inference_does_not_mark_shape_seen(self):
        session = Mock()
        session.run.side_effect = RuntimeError('failed')
        observed = ObservedSession(session)
        with self.assertRaises(RuntimeError):
            observed.run(['output'], {'input': SimpleNamespace(shape=(1,), dtype='float32')})
        self.assertEqual(observed.seen, set())
        self.assertEqual(observed.calls, [])
