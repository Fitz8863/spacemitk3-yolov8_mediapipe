"""Same-frame batch contracts: unchanged hands, scheduling and buffer ownership."""
import ctypes as C
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mediapi_hand import hand_pipeline as hp
from mediapi_hand import ort_native


class Model:
    def __init__(self, path, *_, batch_size=1):
        self.is_palm = 'landmarks' not in str(path)
        self.batch_size = batch_size
        self.inputs = []
        self.closed = False

    def __call__(self, tensor):
        self.inputs.append(tensor.copy())
        if self.is_palm:
            return np.zeros((1,2016,18),np.float32), np.full((1,2016,1),-20,np.float32)
        images = tensor[None] if tensor.ndim == 3 else tensor
        rows = []
        for image in images:
            points = np.array([[112+(i%4-1.5)*16, 175-(i//4)*24, i*.03]
                               for i in range(21)],np.float32)
            points[:,0] += np.float32(image.mean())
            points[0,:2] = [112,180]
            points[5,:2] = [80,105]
            points[9,:2] = [112,90]
            points[13,:2] = [144,105]
            rows.append(points.reshape(63))
        raw = np.stack(rows)
        return raw, np.full((len(rows),1),.95,np.float32), np.full((len(rows),1),.9,np.float32), raw*.001

    def close(self):
        self.closed = True


class BatchPipelineTests(unittest.TestCase):
    def setUp(self):
        patches = [patch.object(hp,'ONNXModel',Model),
                   patch.dict(sys.modules,{'mediapi_hand.ort_native':SimpleNamespace(Model=Model)})]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.frame = np.full((240,320,3),64,np.uint8)
        self.frame[:,160:] = 192
        self.rois = [(90.,120.,160.,.1),(230.,120.,160.,-.1)]

    def pipeline(self, batch):
        pipeline = hp.HandPipeline(Path('fake'),backend='onnx',cpu_optimization=True,
                                   landmark_overlap=True,landmark_batch=batch)
        self.addCleanup(pipeline.close)
        return pipeline

    def test_two_hands_match_single_calls_and_keep_detection_schedule(self):
        for initial in [[],self.rois[:1],self.rois]:
            serial,batch = self.pipeline(False),self.pipeline(True)
            serial.rois,batch.rois = initial.copy(),initial.copy()
            for _ in range(4):
                left,left_stats = serial.process(self.frame)
                right,right_stats = batch.process(self.frame)
                self.assertEqual((left_stats['palm_runs'],left_stats['landmark_runs']),
                                 (right_stats['palm_runs'],right_stats['landmark_runs']))
                self.assertEqual(len(left),len(right))
                for a,b in zip(left,right):
                    for key in ['points','world']:
                        np.testing.assert_array_equal(a[key],b[key])
                    for key in ['roi','label','presence','handedness_score']:
                        self.assertEqual(a[key],b[key])
                self.assertEqual(serial.rois,batch.rois)
            if len(initial) == 2:
                self.assertEqual(len(serial.landmark.inputs),8)
                self.assertEqual(len(batch.landmark.inputs),0)
                self.assertEqual(len(batch.landmark_batch.inputs),4)
                for index,tensor in enumerate(batch.landmark_batch.inputs):
                    for hand in range(2):
                        np.testing.assert_array_equal(tensor[hand],serial.landmark.inputs[index*2+hand])
            else:
                self.assertEqual(len(batch.landmark_batch.inputs),0)

    def test_one_valid_roi_uses_original_model(self):
        for rois in [self.rois[:1],[self.rois[0],(230.,120.,1.,0.)]]:
            pipeline = self.pipeline(True)
            pipeline.rois = rois.copy()
            hands,stats = pipeline.process(self.frame)
            self.assertEqual(len(hands),1)
            self.assertEqual(stats['landmark_runs'],1)
            self.assertEqual(len(pipeline.landmark.inputs),1)
            self.assertEqual(len(pipeline.landmark_batch.inputs),0)

    def test_pending_batch_keeps_input_alive_and_close_waits_for_call(self):
        pipeline = self.pipeline(True)
        pipeline.rois = self.rois.copy()
        entered,release = threading.Event(),threading.Event()
        model = pipeline.landmark_batch
        errors = []
        class Blocking:
            def __call__(_,tensor):
                saved = tensor.copy()
                entered.set()
                if not release.wait(2):
                    raise RuntimeError('test did not release batch call')
                np.testing.assert_array_equal(tensor,saved)
                return model(tensor)
            def close(_):
                model.close()
        pipeline.landmark_batch = Blocking()
        def process():
            try:
                pipeline.process(self.frame)
            except BaseException as exc:
                errors.append(exc)
        runner = threading.Thread(target=process)
        closer = threading.Thread(target=pipeline.close)
        runner.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertTrue(np.shares_memory(pipeline._batch_tensor,pipeline._landmark_buffers[0].tensor))
            self.assertFalse(np.shares_memory(pipeline._landmark_buffers[0].tensor,
                                             pipeline._landmark_buffers[1].tensor))
            closer.start()
            self.assertFalse(model.closed)
        finally:
            release.set()
            runner.join(2)
            if closer.ident is not None:
                closer.join(2)
        self.assertFalse(runner.is_alive() or closer.is_alive())
        self.assertEqual(errors,[])
        self.assertTrue(model.closed)

    def test_batch_run_error_is_propagated_and_sessions_close(self):
        pipeline = self.pipeline(True)
        pipeline.rois = self.rois.copy()
        batch = pipeline.landmark_batch
        class Failing:
            def __call__(_,tensor):
                raise RuntimeError('batch model failed')
            def close(_):
                batch.close()
        pipeline.landmark_batch = Failing()
        with self.assertRaisesRegex(RuntimeError,'batch model failed'):
            pipeline.process(self.frame)
        pipeline.close()
        pipeline.close()
        self.assertTrue(pipeline.palm.closed and pipeline.landmark.closed and batch.closed)

    def test_batch_load_failure_closes_already_loaded_sessions(self):
        sessions = []
        def load(path,*args,**kwargs):
            if 'batch2' in str(path):
                raise RuntimeError('batch load failed')
            model = Model(path,*args,**kwargs)
            sessions.append(model)
            return model
        with patch.object(hp,'ONNXModel',load), \
             patch.dict(sys.modules,{'mediapi_hand.ort_native':SimpleNamespace(Model=load)}):
            with self.assertRaisesRegex(RuntimeError,'batch load failed'):
                hp.HandPipeline(Path('fake'),backend='onnx',cpu_optimization=True,
                                landmark_overlap=True,landmark_batch=True)
        self.assertEqual(len(sessions),2)
        self.assertTrue(all(model.closed for model in sessions))


class NativeBatchShapeTests(unittest.TestCase):
    def test_native_wrapper_warms_and_copies_both_batch_outputs(self):
        class Function:
            def __init__(self,callback):
                self.callback = callback
            def __call__(self,*args):
                return self.callback(*args)
        outputs = [np.arange(size,dtype=np.float32) for size in [126,2,2,126]]
        sizes,deleted = [],[]
        def output(handle,index,count):
            C.cast(count,C.POINTER(C.c_size_t))[0] = outputs[index].size
            return outputs[index].ctypes.data_as(C.POINTER(C.c_float))
        library = SimpleNamespace(
            hm_error=Function(lambda:b'no error'),
            hm_affinity=Function(lambda handle:json.dumps(dict(configured=True,linux_cpus=[11])).encode()),
            hm_create=Function(lambda *args:1),
            hm_run=Function(lambda handle,pointer,size:sizes.append(size) or 0),
            hm_output=Function(output),hm_delete=Function(lambda handle:deleted.append(handle)))
        verification = dict(verified=True,observed_cpus=[11])
        with patch.object(ort_native.C,'CDLL',return_value=library), \
             patch.object(ort_native,'worker_snapshot',return_value={}), \
             patch.object(ort_native,'compare_workers',return_value=verification) as compare:
            model = ort_native.Model('hand_landmarks_detector_batch2.onnx',1,'spacemit','11',batch_size=2)
            self.assertEqual(sizes,[2*224*224*3]*6)
            self.assertEqual(model.binding['observed_cpus'],[11])
            compare.assert_called_once_with({}, {}, [11])
            result = model(np.zeros((2,224,224,3),np.float32))
            self.assertEqual([value.shape for value in result],[(2,63),(2,1),(2,1),(2,63)])
            outputs[0].fill(-1)
            self.assertEqual(result[0][0,0],0)
            model.close()
        self.assertEqual(deleted,[1])


if __name__ == '__main__':
    unittest.main()
