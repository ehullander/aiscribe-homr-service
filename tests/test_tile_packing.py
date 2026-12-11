import unittest

import cv2
import numpy as np

from structural.detector import _predict


class TilePackingTests(unittest.TestCase):
    def test_tensors_match_original_padded_tiles_at_every_batch_boundary(self):
        for shape in ((91, 147, 3), (640, 960, 3), (641, 801, 3)):
            image = np.random.default_rng(12).integers(0, 256, shape, dtype=np.uint8)
            gray = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8)).apply(
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            height, width = gray.shape
            expected = []
            for yy in range(0, max(height, 320), 320):
                y = max(0, min(yy, height - 320))
                for xx in range(0, max(width, 320), 320):
                    x = max(0, min(xx, width - 320))
                    h, w = min(320, height-y), min(320, width-x)
                    tile = np.full((3, 320, 320), 255, dtype=np.float32)
                    tile[:, :h, :w] = gray[y:y+h, x:x+w]
                    expected.append(tile)
            expected = np.stack(expected)

            for batch_size in (None, 1, 2, 4):
                with self.subTest(shape=shape, batch_size=batch_size):
                    batches = []

                    class Session:
                        def run(self, outputs, inputs):
                            batch = inputs['input']
                            self_outer.assertTrue(batch.flags.c_contiguous)
                            self_outer.assertEqual(batch.dtype, np.float32)
                            batches.append(batch.copy())
                            return [np.broadcast_to(np.zeros((), dtype=np.float32),
                                                    (len(batch), 6, 320, 320))]

                    self_outer = self
                    _predict(image, 'unused', session=Session(), batch_size=batch_size)
                    np.testing.assert_array_equal(np.concatenate(batches), expected)
                    self.assertLessEqual(max(map(len, batches)), batch_size or len(expected))


if __name__ == '__main__':
    unittest.main()
