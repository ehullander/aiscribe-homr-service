"""Reuse verified CPU sessions; do not load a model for each crop.

SPDX-License-Identifier: AGPL-3.0-or-later
"""
from functools import lru_cache


@lru_cache(maxsize=2)
def session_for(model, provider='CPUExecutionProvider'):
    import onnxruntime as ort
    if provider not in ('CPUExecutionProvider','CUDAExecutionProvider'):
        raise ValueError('Unsupported inference provider')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    providers = [provider]
    if provider == 'CUDAExecutionProvider':
        ort.preload_dlls()
        providers = [(provider, {'use_tf32':0})]
    session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
    if provider == 'CUDAExecutionProvider' and session.get_providers()[0] != provider:
        raise RuntimeError('CUDA inference provider did not initialize')
    return session
