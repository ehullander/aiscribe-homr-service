"""Validate the graph used by the decoder tap. SPDX-License-Identifier: AGPL-3.0-or-later."""
from pathlib import Path
import sys
import onnx
from structural.decoder_tap import decoder_model


def check(path):
    m = onnx.load(path)
    node = m.graph.node[-1]
    assert node.op_type == 'Conv' and node.output[0] == 'output'
    assert node.input[0] == 'relu_26'
    m.graph.output.append(onnx.helper.make_tensor_value_info(
        node.input[0], onnx.TensorProto.FLOAT, [None, 16, 320, 320]))
    onnx.checker.check_model(m)
    assert m.SerializeToString() == decoder_model(path)


if __name__ == '__main__':
    check(Path(sys.argv[1]))
