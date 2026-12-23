"""SPDX-License-Identifier: AGPL-3.0-or-later."""
import ctypes
import unittest
from unittest.mock import MagicMock, Mock

import numpy as np

from structural.decoder_bands import ResidentBatch
from structural.decoder_tap import DecoderTap
from structural.inference_trace import ObservedSession
from structural.shared_decoder import SharedSlot, SharedSlots


class SharedDecoderTest(unittest.TestCase):
    def batch(self, slot):
        rng = np.random.default_rng(1493)
        scores = rng.standard_normal((12, 6, 320, 320), dtype='f')
        source = np.floor(rng.random((12, 3, 320, 320), dtype='f')*255)
        decoder = rng.standard_normal((12, 16, 320, 320), dtype='f')
        session = MagicMock()
        session.run.return_value = scores, decoder
        session.io_binding.return_value.get_outputs.return_value = [Mock(numpy=lambda: scores)]
        batch = ResidentBatch(slot)
        out = DecoderTap(ObservedSession(session), batch, (500, 1920, 3)).run(['output'], {'input': source})
        self.assertIs(out[0], scores)
        return session, batch

    def test_only_the_decoder_stays_behind(self):
        size = 12*16*320*320*4
        plain, a = self.batch(None)
        bound, b = self.batch(SharedSlot(4096, size))
        self.assertEqual((a.shared, b.shared), (False, True))
        bound.run.assert_not_called()
        binding = bound.io_binding.return_value
        self.assertEqual(binding.bind_output.call_args_list[1].args,
                         ('relu_26', 'cuda', 0, np.float32, [12, 16, 320, 320], 4096))
        binding.synchronize_outputs.assert_called_once_with()
        rows = [0, 179, 180, 319, 320, 499]
        x, *planes = a.select(rows, rows)
        y, *same = b.select(rows, rows)
        self.assertEqual(y.shape, (6, 1, 1920))
        np.testing.assert_array_equal(x[:, :1], y)
        for one, two in zip(planes, same, strict=True):
            np.testing.assert_array_equal(one, two)

    def test_a_page_too_large_for_the_slot_is_read_as_before(self):
        session, batch = self.batch(SharedSlot(4096, 12*16*320*320*4-1))
        self.assertFalse(batch.shared)
        session.io_binding.assert_not_called()

    def test_each_handle_is_mapped_once_and_the_context_is_restored(self):
        cuda = Mock()
        for name in ('cuInit', 'cuDeviceGet', 'cuDevicePrimaryCtxRetain', 'cuCtxPushCurrent_v2', 'cuCtxPopCurrent_v2'):
            getattr(cuda, name).return_value = 0

        def opened(base, handle, flags):
            base._obj.value = 1 << 33
            self.assertEqual(flags, 1)
            self.assertEqual(ctypes.string_at(ctypes.byref(handle), 64), bytes(range(64)))
            return 0
        cuda.cuIpcOpenMemHandle_v2.side_effect = opened
        slots = SharedSlots(cuda)
        wire = dict(handle=bytes(range(64)).hex(), offset=512, size=1024)
        self.assertEqual([slots.open(wire).address for _ in range(2)], [(1 << 33)+512]*2)
        cuda.cuIpcOpenMemHandle_v2.assert_called_once()
        cuda.cuCtxPopCurrent_v2.assert_called_once()
        cuda.cuIpcOpenMemHandle_v2.side_effect = None
        cuda.cuIpcOpenMemHandle_v2.return_value = 201
        with self.assertRaisesRegex(RuntimeError, '201'):
            slots.open(dict(wire, handle=bytes(64).hex()))
        self.assertEqual(cuda.cuCtxPopCurrent_v2.call_count, 2)
        for bad in dict(wire, offset=-1), dict(wire, size=0), dict(wire, handle='00'):
            with self.assertRaises(ValueError):
                slots.open(bad)


if __name__ == '__main__':
    unittest.main()
