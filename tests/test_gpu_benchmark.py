import sys
import os
import unittest
from unittest.mock import Mock,patch
import numpy as np
from structural import detector,runtime


class GpuBenchmarkTests(unittest.TestCase):
    def test_page_batch_retains_exact_tiles_and_merged_masks(self):
        image=np.random.default_rng(13).integers(0,256,size=(650,470,3),dtype=np.uint8)
        class Session:
            def __init__(self):self.batches=[]
            def run(self,outputs,inputs):
                batch=inputs['input'];self.batches.append(batch.copy())
                # Deterministic labels that depend on the exact submitted ink.
                return [np.eye(6,dtype=np.float32)[batch[:,0].astype(np.uint8)%6].transpose(0,3,1,2)]
        cpu,gpu=Session(),Session()
        a=detector._predict(image,'unused',session=cpu,batch_size=2)
        b=detector._predict(image,'unused',session=gpu,batch_size=None)
        self.assertEqual(len(cpu.batches),3)
        self.assertEqual(len(gpu.batches),1)
        np.testing.assert_array_equal(np.concatenate(cpu.batches),gpu.batches[0])
        for key in ('preprocessed','notehead','staff','symbols','clefs_keys','stems_rest'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))

    def test_cuda_session_rejects_silent_cpu_fallback(self):
        ort=Mock()
        ort.InferenceSession.return_value.get_providers.return_value=['CPUExecutionProvider']
        runtime.session_for.cache_clear()
        with patch.dict(sys.modules,onnxruntime=ort):
            with self.assertRaisesRegex(RuntimeError,'did not initialize'):
                runtime.session_for('unused','CUDAExecutionProvider')
        self.assertEqual(ort.InferenceSession.call_args.kwargs['providers'],[('CUDAExecutionProvider',{'use_tf32':0})])

    def test_worker_thread_setting_changes_cuda_cpu_work_only(self):
        for count in ('1','3','4','8'):
            ort=Mock();ort.InferenceSession.return_value.get_providers.return_value=['CUDAExecutionProvider']
            runtime.session_for.cache_clear()
            with patch.dict(sys.modules,onnxruntime=ort),patch.dict(os.environ,JAMSCRIBE_CPU_THREADS=count):
                runtime.session_for('unused','CUDAExecutionProvider')
                self.assertEqual(ort.SessionOptions.return_value.intra_op_num_threads,int(count))
                runtime.session_for('unused-cpu','CPUExecutionProvider')
                self.assertEqual(ort.SessionOptions.return_value.intra_op_num_threads,2)

    def test_cuda_search_policy_is_explicit_and_cpu_is_unchanged(self):
        ort=Mock();ort.InferenceSession.return_value.get_providers.return_value=['CUDAExecutionProvider']
        for search in ('HEURISTIC', 'DEFAULT', 'EXHAUSTIVE'):
            runtime.session_for.cache_clear()
            with patch.dict(sys.modules,onnxruntime=ort),patch.dict(os.environ,HOMR_CUDNN_SEARCH=search):
                runtime.session_for('unused','CUDAExecutionProvider')
                self.assertEqual(ort.InferenceSession.call_args.kwargs['providers'], [('CUDAExecutionProvider', {'use_tf32':0, 'cudnn_conv_algo_search':search})])
                runtime.session_for('cpu','CPUExecutionProvider')
                self.assertEqual(ort.InferenceSession.call_args.kwargs['providers'], ['CPUExecutionProvider'])
        runtime.session_for.cache_clear()
        with patch.dict(sys.modules,onnxruntime=ort),patch.dict(os.environ,HOMR_CUDNN_SEARCH='invalid'):
            with self.assertRaises(ValueError):runtime.session_for('bad','CUDAExecutionProvider')

    def test_shared_cuda_libraries_are_loaded_without_changing_cpu(self):
        ort=Mock();ort.InferenceSession.return_value.get_providers.return_value=['CUDAExecutionProvider']
        runtime.session_for.cache_clear()
        with patch.dict(sys.modules,onnxruntime=ort),patch.dict(os.environ,HOMR_CUDA_LIBRARY_DIR='/cuda',HOMR_CUDNN_LIBRARY_DIR='/cudnn'):
            runtime.session_for('unused','CUDAExecutionProvider')
        self.assertEqual(ort.preload_dlls.call_count,2)
        ort.preload_dlls.assert_any_call(cuda=True,cudnn=False,directory='/cuda')
        ort.preload_dlls.assert_any_call(cuda=False,cudnn=True,directory='/cudnn')

    def test_default_cpu_provider_is_preserved(self):
        ort=Mock()
        runtime.session_for.cache_clear()
        with patch.dict(sys.modules,onnxruntime=ort):runtime.session_for('unused')
        self.assertEqual(ort.InferenceSession.call_args.kwargs['providers'],['CPUExecutionProvider'])
        ort.preload_dlls.assert_not_called()


if __name__=='__main__':unittest.main()
