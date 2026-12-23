"""Local float32 decoder row transport. SPDX-License-Identifier: AGPL-3.0-or-later."""
import numpy as np


def _indices(rows, height):
    y = np.asarray(rows)
    if y.size == 0:
        y = np.empty(0, dtype=np.intp)
    if (y.ndim != 1 or y.dtype.kind != 'i' or len(y) > height
            or (len(y) and (y[0] < 0 or y[-1] >= height or np.any(y[1:] <= y[:-1])))):
        raise ValueError('Invalid decoder row selection')
    # Final tile is shifted up to end at the last pixel. For repeated
    # rows the earlier tile contributes first, as in the original merge.
    last = (height - 1) // 320
    start = max(0, height - 320)
    group = y // 320
    first = group, y - np.minimum(group * 320, start)
    overlap = np.flatnonzero((y >= start) & (group < last))
    second = np.full(len(overlap), last, dtype=np.intp), y[overlap] - start
    return first, overlap, second


def _rows(batch, indices):
    """Yield (slice, scanlines) for a few rows at a time, in channel order.

    Small pieces reuse ordinary heap memory. One gather of a whole page is a
    fresh ~100 MB array, which Linux can take seconds to provide (AIScribe #1505).
    """
    # Six tiles across.
    view = batch.reshape(-1, 6, *batch.shape[1:]).swapaxes(1, -2)
    channels = batch.shape[1] if batch.ndim == 4 else 1
    tiles, rows = indices
    for start in range(0, len(rows), 8):
        part = slice(start, start+8)
        yield part, view[tiles[part], rows[part]].reshape(-1, channels, 1920)


class RowBuffer:
    """Grow-only reply storage for one serial stdio worker."""
    def __init__(self):
        self._data = np.empty(0, np.uint8)

    def reserve(self, size):
        if len(self._data) < size:
            self._data = np.empty(size, np.uint8)
            self._data[:] = 0  # take the page faults now, not during a page

    def arrays(self, *layouts):
        sizes = [int(np.prod(shape))*np.dtype(dtype).itemsize for shape, dtype in layouts]
        starts = np.cumsum([0] + [-(-size//64)*64 for size in sizes])
        self.reserve(int(starts[-1]))
        return [self._data[start:start+size].view(dtype).reshape(shape)
                for start, size, (shape, dtype) in zip(starts, sizes, layouts)]


class ResidentBatch:
    """One request's arrays. Never retain a view of the reusable input buffer.

    decoder is None when it was written to the parent's GPU slot instead.
    """
    def __init__(self, slot=None):
        self.slot = slot

    @property
    def shared(self):
        return self.decoder is None

    def capture(self, shape, gray, labels, soft, decoder):
        h, w = shape[:2]
        if (w != 1920 or h < 2 or gray.shape != (6*((h+319)//320),320,320)
                or (self.slot is None if decoder is None else decoder.dtype != np.float32)
                or hasattr(self, 'height')):
            raise ValueError('Unexpected decoder grid')
        self.height = h
        self.gray, self.labels, self.soft, self.decoder = gray, labels, soft, decoder

    def select(self, grid, evidence, buffer=None):
        """The four arrays. With a shared buffer they last until its next use."""
        first, duplicate, second = _indices(grid, self.height)
        rows = len(evidence), 1, 1920
        features, gray, labels, soft = (buffer or RowBuffer()).arrays(
            ((len(grid), 1 if self.shared else 17, 1920), np.float32), (rows, self.gray.dtype),
            (rows, self.labels.dtype), (rows, self.soft.dtype))
        sources = [(self.gray, slice(0, 1))]
        if not self.shared:
            sources.append((self.decoder, slice(1, 17)))
        for source, channels in sources:
            for part, values in _rows(source, first):
                features[part, channels] = values
            for part, values in _rows(source, second):
                features[duplicate[part], channels] += values
        for start in range(0, len(duplicate), 8):
            features[duplicate[start:start+8]] *= .5
        first, duplicate, second = _indices(evidence, self.height)
        for target, source in ((gray, self.gray), (labels, self.labels), (soft, self.soft)):
            for part, values in _rows(source, first):
                target[part] = values
        for part, values in _rows(self.gray, second):
            gray[duplicate[part]] = values
        for part, values in _rows(self.labels, second):
            labels[duplicate[part]] += values
            labels[duplicate[part]] //= 2
        for part, values in _rows(self.soft, second):
            soft[duplicate[part]] += values
            soft[duplicate[part]] *= .5
        return features, gray, labels, soft


def send_rows(stream, output, request, batches, buffer=None):
    """Write one JSON frame length per array before the private binary reply."""
    import json
    values = batches[request['rows']].select(request['grid'], request['evidence'], buffer)
    sizes = [value.nbytes for value in values]
    output.write(json.dumps(dict(id=request['id'], sizes=sizes))+'\n')
    output.flush()
    try:
        for value in values:
            if value.size:
                stream.sendall(memoryview(value).cast('B'))
    except Exception as error:
        # Do not return to the stdio loop after a partial frame.
        raise SystemExit('Decoder row stream interrupted') from error
