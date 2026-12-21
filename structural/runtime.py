"""Reuse verified CPU sessions; do not load a model for each crop.

SPDX-License-Identifier: AGPL-3.0-or-later
"""
from functools import lru_cache
import os


@lru_cache(maxsize=2)
def session_for(model, provider='CPUExecutionProvider', *, decoder=False):
    import onnxruntime as ort
    if provider not in ('CPUExecutionProvider','CUDAExecutionProvider'):
        raise ValueError('Unsupported inference provider')
    options = ort.SessionOptions()
    value = os.environ.get('JAMSCRIBE_CPU_THREADS') if provider == 'CUDAExecutionProvider' else None
    if value not in (None, '', *(str(n) for n in range(1, 9))):
        raise ValueError('Invalid worker CPU thread setting')
    options.intra_op_num_threads = int(value) if value else 2
    options.inter_op_num_threads = 1
    providers = [provider]
    if provider == 'CUDAExecutionProvider':
        cuda_dir = os.environ.get('HOMR_CUDA_LIBRARY_DIR')
        cudnn_dir = os.environ.get('HOMR_CUDNN_LIBRARY_DIR')
        if cuda_dir or cudnn_dir:
            if not cuda_dir or not cudnn_dir:
                raise ValueError('Both shared CUDA library directories are required')
            ort.preload_dlls(cuda=True, cudnn=False, directory=cuda_dir)
            ort.preload_dlls(cuda=False, cudnn=True, directory=cudnn_dir)
        else:
            ort.preload_dlls()
        search = os.environ.get('HOMR_CUDNN_SEARCH')
        if search not in (None, '', 'EXHAUSTIVE', 'HEURISTIC', 'DEFAULT'):
            raise ValueError('Invalid HOMR cuDNN search policy')
        settings = {'use_tf32': 0}
        if search:
            settings['cudnn_conv_algo_search'] = search
        providers = [(provider, settings)]
    from .decoder_tap import decoder_model
    session = ort.InferenceSession(decoder_model(model) if decoder else str(model), sess_options=options, providers=providers)
    if provider == 'CUDAExecutionProvider' and session.get_providers()[0] != provider:
        raise RuntimeError('CUDA inference provider did not initialize')
    return session
