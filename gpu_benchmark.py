"""Isolated CPU/GPU parity benchmark. SPDX-License-Identifier: AGPL-3.0-or-later.

No production routing, credentials, SQL, Blob writes or chord recognition.
"""
from base64 import b64decode
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import os
import subprocess

from service import MODEL_SHA256

MASKS=('notehead','symbols','staff','clefs_keys','stems_rest')


def verify_release(root=None):
    root=Path(root or Path(__file__).parent)
    info=json.loads((root/'build-info.json').read_bytes())
    for name,digest in {**info['files'],**info['assets']}.items():
        path=root/name
        if not path.resolve().is_relative_to(root.resolve()) or sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Benchmark release integrity mismatch')
    return info['source_commit']


def handler(job):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from structural import detector,runtime
    value=job['input']
    data=b64decode(value['image_base64'],validate=True)
    if not 0<len(data)<=32*1024*1024 or sha256(data).hexdigest()!=value['source_sha256']:
        raise ValueError('Invalid benchmark input identity')
    model=Path(__file__).parent/'models/segnet.onnx'
    detector._verify_model(model)
    results={};masks={};measurements={}
    with TemporaryDirectory(prefix='homr-gpu-benchmark-') as folder:
        source=Path(folder)/'source.png';source.write_bytes(data)
        for name,provider,batch in [('cpu','CPUExecutionProvider',2),('gpu','CUDAExecutionProvider',None)]:
            loaded=perf_counter();session=runtime.session_for(model,provider)
            load_seconds=perf_counter()-loaded
            samples=[]
            class MeasuredSession:
                def run(self,outputs,inputs):
                    started=perf_counter();result=session.run(outputs,inputs)
                    samples.append(dict(batch=int(inputs['input'].shape[0]),seconds=perf_counter()-started))
                    return result
            def predict(prepared,model):
                result=detector._predict(prepared,model,session=MeasuredSession(),batch_size=batch)
                masks[name]={key:getattr(result,key).copy() for key in MASKS}
                return result
            # Isolate CPU geometry RNG variation from the ONNX provider change.
            # Both branches use exactly the same extraction code on the CPU.
            cv2.setRNGSeed(0)
            started=perf_counter()
            try:
                results[name]=detector.detect(source,model_path=model,predictor=predict)
            except ValueError as error:
                results[name]=dict(error_type=type(error).__name__,no_supported_geometry=True)
            measurements[name]=dict(session_load_seconds=load_seconds,detector_seconds=perf_counter()-started,
                inference_seconds=sum(item['seconds'] for item in samples),batches=samples,providers=session.get_providers())
    differences={}
    if all(name in masks for name in ('cpu','gpu')):
        for key in MASKS:
            a,b=masks['cpu'][key],masks['gpu'][key]
            if a.shape!=b.shape:raise RuntimeError('Provider changed mask shape')
            differences[key]=dict(pixels_changed=int(np.count_nonzero(a!=b)),pixels=int(a.size),
                cpu_sha256=sha256(a.tobytes()).hexdigest(),gpu_sha256=sha256(b.tobytes()).hexdigest())
    # Timers are excluded from geometry parity. Original coordinates and counts
    # remain available in full, including every staff trace and barline.
    timers={'timing','elapsed_seconds','prediction_seconds','geometry_seconds'}
    geometry={name:{k:v for k,v in result.items() if k not in timers} for name,result in results.items()}
    return dict(chart=value['chart'],page=value['page'],source_sha256=value['source_sha256'],
        model_sha256=MODEL_SHA256,geometry=geometry,measurements=measurements,mask_differences=differences,
        geometry_exact=geometry['cpu']==geometry['gpu'],geometry_rng_seed=0,
        versions=dict(onnxruntime=ort.__version__,numpy=np.__version__,opencv=cv2.__version__),
        source_commit=os.environ.get('HOMR_BENCHMARK_COMMIT'),
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total','--format=csv,noheader'],text=True).strip())


if __name__=='__main__':
    if verify_release()!=os.environ.get('HOMR_BENCHMARK_COMMIT'):
        raise RuntimeError('Benchmark commit identity mismatch')
    import runpod
    runpod.serverless.start({'handler':handler})
