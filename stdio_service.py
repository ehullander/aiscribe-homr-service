"""Private local-process GPU adapter. SPDX-License-Identifier: AGPL-3.0-or-later.

One JSON request/reply per line. It has no network credentials or SQL access.
"""
from contextlib import redirect_stdout
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import process_time


def serve():
    output=sys.stdout
    with redirect_stdout(sys.stderr):
        from gpu_benchmark import verify_release
        if verify_release()!=os.environ.get('HOMR_SOURCE_COMMIT'):
            raise RuntimeError('HOMR source identity mismatch')
        import cv2
        if os.environ.get('HOMR_OPENCV_THREADS'):
            threads=int(os.environ['HOMR_OPENCV_THREADS'])
            if not 1<=threads<=1024:raise ValueError('Invalid HOMR OpenCV thread count')
            cv2.setNumThreads(threads)
        from service import StructuralService,MODEL_SHA256
        from structural.detector import detect,_predict
        from structural.runtime import session_for
        model=Path(__file__).parent/'models/segnet.onnx'
        session=session_for(model,'CUDAExecutionProvider')
        def detector(path,model_path):
            cv2.setRNGSeed(0)
            return detect(path,model_path=model_path,predictor=partial(_predict,session=session,batch_size=None))
        service=StructuralService('local-process-only-token-000000000000',model,detector=detector,
            preloader=lambda _:session,source_url=os.environ.get('HOMR_SOURCE_URL',''))
        service.prepare()
    runtime=dict(opencv_threads=cv2.getNumThreads(),
                 onnx_intra_threads=session.get_session_options().intra_op_num_threads,
                 omp_threads=os.environ.get('OMP_NUM_THREADS'))
    output.write(json.dumps(dict(ready=True,model_sha256=MODEL_SHA256,provider='CUDAExecutionProvider',runtime=runtime))+'\n');output.flush()
    for line in sys.stdin:
        request={}
        try:
            request=json.loads(line)
            source=Path(request['source']).resolve()
            if not source.is_relative_to(Path('/tmp').resolve()) or not source.is_file():
                raise ValueError('Invalid local image path')
            data=source.read_bytes()
            if sha256(data).hexdigest()!=request['sha256']:raise ValueError('Image identity changed')
            cpu_started=process_time()
            with redirect_stdout(sys.stderr):
                result=service.detect('Bearer local-process-only-token-000000000000',data,request['sha256'])
            result.update(source=str(source),runtime='runpod-cuda',process_cpu_seconds=process_time()-cpu_started)
            reply=dict(id=request['id'],result=result)
        except Exception as error:
            reply=dict(id=request.get('id'),error=type(error).__name__)
        output.write(json.dumps(reply,allow_nan=False)+'\n');output.flush()


if __name__=='__main__':serve()
