"""Write the decoder straight into GPU memory owned by the caller.

The parent allocates and keeps that memory. This process only maps it, so an
exit here cannot take away a page the parent is reading (AIScribe #1493).
SPDX-License-Identifier: AGPL-3.0-or-later.
"""
import ctypes

import numpy as np

HANDLE_BYTES = 64
PEER_ACCESS = 1  # CU_IPC_MEM_PEER_ACCESS; the driver refused 0 on a 4090


class _Handle(ctypes.Structure):
    _fields_ = [('reserved', ctypes.c_char * HANDLE_BYTES)]


class SharedSlot:
    def __init__(self, address, size, device='cuda'):
        self.address, self.size, self.device = address, size, device

    def fits(self, shape):
        return int(np.prod(shape)) * 4 <= self.size


class SharedSlots:
    """Handles last as long as the parent, so each is mapped once."""
    def __init__(self, library=None):
        self._library, self._context, self._open = library, None, {}

    def _check(self, status):
        if status:
            raise RuntimeError(f'CUDA driver status {status}')

    def _map(self, handle):
        if self._library is None:
            self._library = ctypes.CDLL('libcuda.so.1')
        cuda = self._library
        if self._context is None:
            device, context = ctypes.c_int(), ctypes.c_void_p()
            self._check(cuda.cuInit(0))
            self._check(cuda.cuDeviceGet(ctypes.byref(device), 0))
            # The primary context is the one ONNX Runtime uses.
            self._check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device))
            self._context = context
        # cuda.h maps the plain names to _v2. The unsuffixed symbols are the CUDA 3
        # API and refuse a primary context with status 201.
        self._check(cuda.cuCtxPushCurrent_v2(self._context))
        try:
            base = ctypes.c_uint64()
            value = _Handle.from_buffer_copy(handle)
            self._check(cuda.cuIpcOpenMemHandle_v2(ctypes.byref(base), value, PEER_ACCESS))
            return base.value
        finally:
            cuda.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))

    def open(self, wire):
        raw = bytes.fromhex(wire['handle'])
        offset, size = wire['offset'], wire['size']
        if (len(raw) != HANDLE_BYTES or type(offset) is not int or type(size) is not int
                or offset < 0 or size <= 0):
            raise ValueError('Invalid shared decoder request')
        if raw not in self._open:
            self._open[raw] = self._map(raw)
        return SharedSlot(self._open[raw] + offset, size)


def run_into(session, inputs, shape, slot):
    """The usual scores, with relu_26 left at slot. No copy to the host."""
    binding = session.io_binding()
    for name, value in inputs.items():
        binding.bind_cpu_input(name, value)
    binding.bind_output('output')
    binding.bind_output('relu_26', slot.device, 0, np.float32, list(shape), slot.address)
    session.run_with_iobinding(binding)
    # The parent reads this from another process as soon as we reply.
    binding.synchronize_outputs()
    return binding.get_outputs()[0].numpy()
