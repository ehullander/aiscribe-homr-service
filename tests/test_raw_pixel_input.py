"""SPDX-License-Identifier: AGPL-3.0-or-later

Raw-pixel input and packed-bit mask output for the local stdio service.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from service import RequestError, StructuralService

TOKEN = 'local-process-only-token-000000000000'


class RawPixelServiceTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def detector(path, **options):
            self.calls.append((Path(path), options))
            return dict(systems=[], source_sha256=options.get('source_sha256'))
        self.service = StructuralService(TOKEN, 'model.onnx', detector=detector)
        self.rgb = np.random.default_rng(0).integers(0, 256, (6, 4, 3), dtype=np.uint8)

    def test_pixels_reach_detector_without_a_png(self):
        digest = sha256(self.rgb.tobytes()).hexdigest()
        result = self.service.detect_pixels('Bearer ' + TOKEN, self.rgb, digest, mask_format='packbits')
        path, options = self.calls[-1]
        self.assertIs(options['rgb'], self.rgb)
        self.assertEqual(options['mask_format'], 'packbits')
        self.assertEqual(options['source_sha256'], digest)
        self.assertEqual(result['source_sha256'], digest)
        self.assertNotEqual(path.suffix, '.png')
        self.assertIn('detector_seconds', result['service_timing'])

    def test_png_path_unchanged(self):
        stream = BytesIO(); Image.fromarray(self.rgb).save(stream, format='PNG'); data = stream.getvalue()
        result = self.service.detect('Bearer ' + TOKEN, data, sha256(data).hexdigest())
        path, options = self.calls[-1]
        self.assertEqual(path.name, 'source.png')
        self.assertEqual(set(options), {'model_path'})
        self.assertEqual(result['source_sha256'], sha256(data).hexdigest())

    def test_rejects_bad_pixels_and_credentials(self):
        digest = sha256(self.rgb.tobytes()).hexdigest()
        for bad in (self.rgb.astype(np.uint16), self.rgb[:, :, :2], self.rgb[:, :, 0], [[1]]):
            with self.assertRaises(RequestError):
                self.service.detect_pixels('Bearer ' + TOKEN, bad, digest)
        with self.assertRaises(RequestError):
            self.service.detect_pixels('Bearer wrong', self.rgb, digest)
        self.assertEqual(self.calls, [])


class PackedMaskTests(unittest.TestCase):
    def test_packbits_round_trips_to_png_pixels(self):
        mask = np.random.default_rng(1).random((9, 19)) > 0.5
        packed = np.packbits(mask, axis=1)
        restored = np.unpackbits(packed, axis=1, count=19).astype(bool)
        self.assertTrue((restored == mask).all())


if __name__ == '__main__':
    unittest.main()
