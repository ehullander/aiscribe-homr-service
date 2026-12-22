"""SPDX-License-Identifier: AGPL-3.0-or-later."""
import unittest

import numpy as np

from structural.decoder_bands import ResidentBatch
from structural.decoder_tap import DecoderTap


class ResidentTest(unittest.TestCase):
    def test_shifted_final_tile_and_no_alias_to_input(self):
        from unittest.mock import Mock
        data = np.broadcast_to(np.arange(12,dtype='f')[:,None,None,None], (12,16,320,320))
        scores = np.zeros((12,6,320,320), 'f')
        scores[:6,2] = 1
        scores[6:,3] = 1
        source = np.ones((12,1,320,320), 'f')
        batch = ResidentBatch()
        session = Mock()
        session.run.return_value = scores, data
        out = DecoderTap(session, batch, (500,1920,3)).run(['output'], {'input':source})
        self.assertIs(out[0], scores)
        source.fill(0)
        x, gray, labels, soft = batch.select([179,180,319,320],[0,180,499])
        self.assertEqual(x.shape, (4,17,1920))
        np.testing.assert_array_equal(x[:,1,::320], np.array([[0,3,3,6]]).T+np.arange(6))
        self.assertTrue(np.all(gray == 1))
        np.testing.assert_array_equal(labels[:,0,0], [2,2,3])
        self.assertTrue(soft[0,0,0] > soft[1,0,0] > soft[2,0,0])
        self.assertTrue(all(a.size == 0 for a in batch.select([], [])))
        for selection in ([1,1],[-1],[500],[1.2],[5,3]):
            with self.assertRaises(ValueError):
                batch.select(selection, [])
