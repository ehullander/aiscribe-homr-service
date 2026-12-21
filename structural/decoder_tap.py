"""Expose the frozen decoder without another inference. SPDX-License-Identifier: AGPL-3.0-or-later."""
from hashlib import sha256
import numpy as np

PIN = '6ed36640db4ef5d223098b6d5efe4eda97c66b24a2c72faab8a018c749003a8d'
TAPPED = '0d3a6b418360800b399ee28a5e81cbbc8611416e63d90ac649ce978066ddda01'


def decoder_model(source):
    """The exact serialized ONNX graph produced by tools/export_tap.py.

    Apply only the two recorded GraphProto edits to the digest-locked asset.
    The runtime does not ship a second checkpoint or require an ONNX compiler.
    """
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError('Unexpected segnet for decoder export')
    graph_length = bytes.fromhex('8181aa1b')
    output = bytes.fromhex('62210a0772656c755f323612160a14080112100a000a0208100a0308c0020a0308c002')
    data = b''.join((raw[:25], graph_length, raw[29:57307463], output, raw[57307463:]))
    if sha256(data).hexdigest() != TAPPED:
        raise ValueError('Decoder graph integrity check failed')
    return data


class DecoderTap:
    """A request-local view of one full tile batch from the local stdio worker."""
    def __init__(self, session, destination, shape):
        self.session = session
        self.destination = destination
        self.shape = shape

    def run(self, names, inputs):
        if names != ['output']:
            raise ValueError('Expected the six-class segmentation output')
        original, decoder = self.session.run(['output', 'relu_26'], inputs)
        gray = inputs['input'][:, 0]
        if decoder.shape != (len(gray), 16, 320, 320) or not np.isfinite(decoder).all():
            raise ValueError('Invalid decoder output')
        # An exclusive file in a request-owned temporary directory, outside
        # the service reply. Keep the decoder in float32 until after sampling.
        with self.destination.open('xb') as target:
            np.save(target, np.asarray(self.shape[:2], dtype=np.int32), allow_pickle=False)
            np.save(target, gray.astype('uint8'), allow_pickle=False)
            # Use the original logits to keep the hard labels and the unthresholded
            # notehead channel at the same grid locations, including repeated edges.
            labels = np.empty(gray.shape, dtype=np.uint8)
            soft = np.empty(gray.shape, dtype=np.float32)
            for i, scores in enumerate(original):
                labels[i] = scores.argmax(axis=0)
                probs = np.exp(scores - scores.max(axis=0, keepdims=True))
                soft[i] = probs[2] / probs.sum(axis=0)
            np.save(target, labels, allow_pickle=False)
            np.save(target, soft, allow_pickle=False)
            np.save(target, decoder, allow_pickle=False)
        return [original]
