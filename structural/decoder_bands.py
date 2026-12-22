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
    # Six tiles across. Gather only selected scanlines, keeping channel order.
    view = batch.reshape(-1, 6, *batch.shape[1:]).swapaxes(1, -2)
    channels = batch.shape[1] if batch.ndim == 4 else 1
    return view[indices].reshape(len(indices[0]), channels, 1920)


class ResidentBatch:
    """One request's arrays. Never retain a view of the reusable input buffer."""
    def capture(self, shape, gray, labels, soft, decoder):
        h, w = shape[:2]
        if (w != 1920 or h < 2 or gray.shape != (6*((h+319)//320),320,320)
                or decoder.dtype != np.float32 or hasattr(self, 'height')):
            raise ValueError('Unexpected decoder grid')
        self.height = h
        self.gray, self.labels, self.soft, self.decoder = gray, labels, soft, decoder

    def select(self, grid, evidence):
        first, duplicate, second = _indices(grid, self.height)
        features = np.empty((len(grid), 17, 1920), np.float32)
        features[:, :1] = _rows(self.gray, first)
        features[:, 1:] = _rows(self.decoder, first)
        if len(duplicate):
            features[duplicate, :1] += _rows(self.gray, second)
            features[duplicate, 1:] += _rows(self.decoder, second)
            features[duplicate] *= .5
        first, duplicate, second = _indices(evidence, self.height)
        gray = _rows(self.gray, first)
        labels = _rows(self.labels, first)
        soft = _rows(self.soft, first)
        if len(duplicate):
            gray[duplicate] = _rows(self.gray, second)
            labels[duplicate] += _rows(self.labels, second)
            labels[duplicate] //= 2
            soft[duplicate] += _rows(self.soft, second)
            soft[duplicate] *= .5
        return features, gray, labels, soft


def send_rows(stream, output, request, batches):
    """Write one JSON frame length per array before the private binary reply."""
    import json
    values = batches[request['rows']].select(request['grid'], request['evidence'])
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
