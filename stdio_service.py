"""Private local-process GPU adapter. SPDX-License-Identifier: AGPL-3.0-or-later.

One JSON request/reply per line. It has no network credentials or SQL access.
"""
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import socket


def _run_detector(detect, path, args, tap):
    # The decoder batch is complete before staff geometry is computed. Preserve
    # it for the caller's existing OpenCV fallback without inventing geometry.
    from structural.detector import NO_NOTEHEADS
    try:
        return detect(path, **args)
    except ValueError as exc:
        if tap is None or exc.args != (NO_NOTEHEADS,):
            raise
        if not (tap.is_file() if isinstance(tap, Path) else hasattr(tap, 'height')):
            raise
        return dict(decoder_only='no_noteheads')


def _warm_prediction(session, tile_buffer):
    """Prime the page-size CUDA convolutions before advertising this process."""
    from time import perf_counter
    import numpy as np
    start = perf_counter()
    # Six by nine 320px tiles, the same batch as a 1920 x 2800 page.
    # The real prediction overwrites every active element of the input.
    batch = tile_buffer.acquire(54, 320)
    batch.fill(255)
    scores, = session.run(['output'], {'input': batch})
    if (scores.shape != (54, 6, 320, 320) or
            not np.isfinite(scores[:, :, 160, 160]).all()):
        raise RuntimeError('Invalid segmentation warm-up')
    return round(perf_counter() - start, 6)


def serve():
    output=sys.stdout
    with redirect_stdout(sys.stderr):
        from gpu_benchmark import verify_release
        if verify_release()!=os.environ.get('HOMR_SOURCE_COMMIT'):
            raise RuntimeError('HOMR source identity mismatch')
        import cv2
        configured_threads=os.environ.get('JAMSCRIBE_CPU_THREADS')
        if configured_threads not in (None, '', *(str(n) for n in range(1, 9))):
            raise ValueError('Invalid worker CPU thread setting')
        if configured_threads:cv2.setNumThreads(int(configured_threads))
        from service import StructuralService,MODEL_SHA256
        from structural.detector import TileBuffer,detect,_predict
        from structural.runtime import session_for
        model=Path(__file__).parent/'models/segnet.onnx'
        from structural.decoder_tap import DecoderTap
        from structural.decoder_bands import ResidentBatch, RowBuffer, send_rows
        from structural.shared_decoder import SharedSlots
        batches = {}
        shared_slots = SharedSlots()
        row_buffer = RowBuffer()
        row_buffer.reserve(160*1024**2)  # a dense page needs about 105 MB
        fd = os.environ.pop('HOMR_ROW_FD', None)
        stream = socket.socket(fileno=int(fd)) if fd is not None else None
        session=session_for(model,'CUDAExecutionProvider', decoder=True)
        from structural.inference_trace import ObservedSession
        from structural.slow_call import watch_slow_call
        observed_session=ObservedSession(session)
        diagnostic_request=False
        request_context={}
        tap = None
        tile_buffer = TileBuffer()
        def predict(prepared,model):
            with watch_slow_call('homr_prediction',dict(request_context,
                    worker_id=service.worker_id,shape=list(prepared.shape),pid=os.getpid())):
                feed = (DecoderTap(observed_session, tap, prepared.shape)
                        if tap is not None else observed_session)
                return _predict(prepared,model,session=feed,batch_size=None,tile_buffer=tile_buffer)
        def detector(path,model_path,**options):
            cv2.setRNGSeed(0)
            observed_session.begin_request()
            args=dict(model_path=model_path,predictor=predict,**options)
            details=None
            if diagnostic_request:
                from structural.diagnostics import observe
                result,details=observe(_run_detector,detect,path,args,tap)
            else:
                result=_run_detector(detect,path,args,tap)
            result['inference_profile']=dict(calls=observed_session.calls)
            if details is not None:result['inference_profile']['diagnostic']=details
            return result
        service=StructuralService('local-process-only-token-000000000000',model,detector=detector,
            preloader=lambda _:session,source_url=os.environ.get('HOMR_SOURCE_URL',''))
        service.prepare()
        warmup_seconds = _warm_prediction(session, tile_buffer)
    output.write(json.dumps(dict(ready=True,warmup_seconds=warmup_seconds,model_sha256=MODEL_SHA256,provider='CUDAExecutionProvider',
        resident_rows=stream is not None, shared_decoder=stream is not None, input_formats=['png','rgb8'],mask_formats=['png','packbits'],
        cpu_config=dict(opencv_threads=cv2.getNumThreads(),ort_intra_threads=session.get_session_options().intra_op_num_threads,
                        ort_inter_threads=session.get_session_options().inter_op_num_threads)))+'\n');output.flush()
    for line in sys.stdin:
        request={}
        tap = None
        try:
            request=json.loads(line)
            if request.get('release'):
                batches.pop(request['release'], None)
                output.write(json.dumps(dict(id=request['id'], released=True))+'\n')
                output.flush()
                continue
            if request.get('rows'):
                send_rows(stream, output, request, batches, row_buffer)
                continue
            source=Path(request['source']).resolve()
            if (not any(source.is_relative_to(Path(root).resolve()) for root in ('/tmp','/dev/shm'))
                    or not source.is_file()):
                raise ValueError('Invalid local image path')
            if request.get('resident'):
                if stream is None or request['id'] in batches:
                    raise ValueError('Invalid decoder request')
                slot = None
                if request.get('shared'):
                    try:
                        slot = shared_slots.open(request['shared'])
                    except Exception as error:
                        # The page is still read; its rows travel as before.
                        print('Shared decoder memory unavailable:', type(error).__name__, error,
                              file=sys.stderr, flush=True)
                tap = ResidentBatch(slot)
            elif request.get('decoder'):
                target = Path(request['decoder']).resolve()
                if target.name != 'tiles.npy' or not target.is_relative_to(Path('/tmp').resolve()) or not target.parent.name.startswith('cp5-decoder-'):
                    raise ValueError('Invalid local decoder destination')
                tap = target
            data=source.read_bytes()
            if sha256(data).hexdigest()!=request['sha256']:raise ValueError('Image identity changed')
            diagnostic_request=request.get('profile_cpu') is True
            request_context=dict(request_id=str(request.get('id',''))[:96],
                                 job_id=str(request.get('job_id',''))[:96])
            pixels=request.get('pixels')
            with redirect_stdout(sys.stderr):
                if pixels is None:
                    result=service.detect('Bearer local-process-only-token-000000000000',data,request['sha256'])
                else:
                    # Raw RGB rows written by the local pipeline: no PNG encode or decode.
                    import numpy as np
                    shape=pixels.get('shape')
                    if (pixels.get('format')!='rgb8' or not isinstance(shape,list) or len(shape)!=3 or shape[2]!=3
                            or not all(type(v) is int and v>0 for v in shape) or len(data)!=shape[0]*shape[1]*3):
                        raise ValueError('Invalid raw pixel request')
                    rgb=np.frombuffer(data,dtype=np.uint8).reshape(shape)
                    result=service.detect_pixels('Bearer local-process-only-token-000000000000',rgb,request['sha256'],
                                                 mask_format=request.get('mask_format','png'))
            result.update(source=str(source),runtime='runpod-cuda')
            reply=dict(id=request['id'],result=result)
            if isinstance(tap, ResidentBatch):
                reply['height'] = tap.height
                reply['shared'] = tap.shared
                batches[request['id']] = tap
        except Exception as error:
            reply=dict(id=request.get('id'),error=type(error).__name__)
        tap = None
        output.write(json.dumps(reply,allow_nan=False)+'\n');output.flush()


if __name__=='__main__':serve()
