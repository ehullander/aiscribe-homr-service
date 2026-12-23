"""SPDX-License-Identifier: AGPL-3.0-or-later"""
import unittest
from unittest.mock import Mock
import numpy as np

from stdio_service import _warm_prediction


class WarmupTests(unittest.TestCase):
    def test_one_page_synchronous_no_decoder_export(self):
        tiles, session = Mock(), Mock()
        session.run.return_value = [np.broadcast_to(np.float32(0), (54, 6, 320, 320))]
        self.assertGreaterEqual(_warm_prediction(session, tiles), 0)
        tiles.acquire.assert_called_once_with(54, 320)
        tiles.acquire.return_value.fill.assert_called_once_with(255)
        session.run.assert_called_once_with(['output'], {'input':tiles.acquire.return_value})

    def test_failed_session_never_returns_ready(self):
        for err in (RuntimeError('CUDA'), ValueError('shape')):
            with self.subTest(err=err):
                session = Mock()
                session.run.side_effect = err
                with self.assertRaises(type(err)):
                    _warm_prediction(session, Mock())
        for values in (np.zeros((1, 6, 320, 320)), np.broadcast_to(np.float32('nan'), (54, 6, 320, 320))):
            session = Mock()
            session.run.return_value = [values]
            with self.assertRaisesRegex(RuntimeError,'Invalid segmentation'):
                _warm_prediction(session, Mock())
