"""Capture routing and preview ownership without starting hardware pipelines."""
import ctypes as C
import json
import multiprocessing as mp
from pathlib import Path
import queue
import tempfile
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from all_app.shared import SharedFrames
from all_app import workers


class Function:
    def __init__(self,fn):
        self.fn=fn
    def __call__(self,*args):
        return self.fn(*args)


class CaptureTests(unittest.TestCase):
    def run_camera(self,consumers,display=False,gpu_error=False,prepare_tensor=None):
        shared=SharedFrames(mp.get_context('spawn'),16,12,8,3,consumers=consumers)
        stop=threading.Event();start=threading.Event();start.set();events=queue.Queue()
        calls=[]
        def read(handle,target,size,pts,timeout):
            image=np.ctypeslib.as_array(C.cast(target,C.POINTER(C.c_uint8)),shape=(size,))
            image[:16*12]=96;image[16*12::2]=38;image[16*12+1::2]=221
            C.cast(pts,C.POINTER(C.c_double))[0]=100.
            stop.set()  # Publish exactly one frame, then close normally.
            return 1
        def gpu_run(handle,nv12,width,height,tensor,size,scale,px,py,elapsed):
            calls.append(('gpu_run',width,height))
            if gpu_error:return 1
            output=np.ctypeslib.as_array(C.cast(tensor,C.POINTER(C.c_float)),shape=(size,))
            output.fill(7)
            C.cast(scale,C.POINTER(C.c_float))[0]=40.
            return 0
        lib=SimpleNamespace(
            cam_open=Function(lambda *args:101),cam_read=Function(read),
            cam_error=Function(lambda:b'fake camera error'),
            cam_status=Function(lambda h:json.dumps({'width':16,'height':12,'fps':30,'backend':'vpu'}).encode()),
            cam_close=Function(lambda h:calls.append(('cam_close',h))),
            gp_create=Function(lambda *args:202),gp_run=Function(gpu_run),
            gp_error=Function(lambda:b'fake gpu error'),
            gp_device=Function(lambda h:b'fake GPU'),
            gp_close=Function(lambda h:calls.append(('gp_close',h))))
        stream={'name':'camera2','type':'camera','source':'/dev/video3','width':16,'height':12,'fps':30,'decoder':'vpu'}
        if prepare_tensor is not None:stream['prepare_tensor']=prepare_tensor
        cfg={'streams':[stream],'display':{'enabled':display},'pipeline':{'prepare_fps':21}}
        with tempfile.TemporaryDirectory() as directory,patch.object(workers,'bind_cpu'),patch.object(workers,'load_library',return_value=lib):
            workers.capture_source('camera2',cfg,shared,stop,start,events,directory)
            info=json.loads(Path(directory,'camera2.source.json').read_text())
        messages=[]
        while not events.empty():messages.append(events.get())
        return shared,info,calls,messages

    def test_yolo_camera_prepares_gpu_tensor_even_with_legacy_false_override(self):
        shared,info,calls,messages=self.run_camera(['yolov8n','yolov8s'],prepare_tensor=False)
        self.assertTrue(info['prepare_tensor'])
        self.assertEqual(info['gpu'],'fake GPU')
        self.assertIn(('gpu_run',16,12),calls)
        packet=shared.consume('yolov8n',-1,threading.Event(),copy_preview=False)
        self.assertTrue(np.all(packet['tensor']==7))
        self.assertEqual(float(packet['meta'][3]),40.)
        self.assertIsNone(packet['preview']);shared.release(packet)
        self.assertEqual(list(shared.refs),[0,0,0])
        self.assertFalse(any(m['kind']=='error' for m in messages))
        self.assertEqual(calls[-2:],[('gp_close',202),('cam_close',101)])

    def test_second_camera_provides_yolo_tensor_and_hand_bgr_to_three_workers(self):
        shared,info,calls,messages=self.run_camera(['yolov8n_2','yolov8s_2','mediapi_2'],display=True)
        self.assertTrue(info['prepare_tensor'])
        self.assertIn(('gpu_run',16,12),calls)
        packets=[shared.consume(name,-1,threading.Event()) for name in shared.consumers]
        self.assertEqual(sum(shared.refs),3)
        self.assertTrue(np.all(packets[0]['tensor']==7))
        self.assertTrue(np.all(packets[1]['tensor']==7))
        self.assertGreater(float(packets[2]['bgr'].std()),1.)
        self.assertNotIn('tensor',packets[2])
        original=packets[1]['preview'].copy()
        packets[0]['preview'].fill(255)
        np.testing.assert_array_equal(packets[1]['preview'],original)
        for packet in packets:shared.release(packet)
        self.assertEqual(sum(shared.refs),0)
        self.assertFalse(any(m['kind']=='error' for m in messages))

    def test_second_mediapi_only_route_does_not_prepare_yolo_tensor(self):
        shared,info,calls,messages=self.run_camera(['mediapi_2'])
        self.assertFalse(info['prepare_tensor'])
        packet=shared.consume('mediapi_2',-1,threading.Event(),copy_preview=False)
        self.assertGreater(float(packet['bgr'].std()),1.)
        shared.release(packet)
        self.assertFalse(any(call[0]=='gpu_run' for call in calls))
        self.assertFalse(any(m['kind']=='error' for m in messages))

    def test_mediapi_only_camera_does_not_run_yolo_preprocessor(self):
        shared,info,calls,messages=self.run_camera(['mediapi'])
        self.assertFalse(info['prepare_tensor'])
        self.assertFalse(any(call[0]=='gpu_run' for call in calls))
        packet=shared.consume('mediapi',-1,threading.Event(),copy_preview=False)
        self.assertGreater(float(packet['bgr'].std()),1.)
        shared.release(packet)
        self.assertFalse(any(m['kind']=='error' for m in messages))

    def test_gpu_failure_aborts_slot_and_closes_both_handles(self):
        shared,info,calls,messages=self.run_camera(['yolov8n'],gpu_error=True)
        self.assertEqual(shared.latest.value,-1)
        self.assertEqual(list(shared.refs),[0,0,0])
        self.assertEqual(calls[-2:],[('gp_close',202),('cam_close',101)])
        errors=[m for m in messages if m['kind']=='error']
        self.assertEqual(len(errors),1);self.assertIn('fake gpu error',errors[0]['error'])

    def test_yolo_camera_preview_uses_its_captured_frame(self):
        shared,info,calls,messages=self.run_camera(['yolov8n','yolov8s'],display=True)
        packet=shared.consume('yolov8n',-1,threading.Event())
        self.assertGreater(float(packet['preview'].std()),1.)
        self.assertTrue(np.all(packet['tensor']==7))
        shared.release(packet)
        self.assertFalse(any(m['kind']=='error' for m in messages))


class PreviewTests(unittest.TestCase):
    def test_resizing_keeps_u_and_v_channels_separate(self):
        width,height=16,12
        source=np.empty((height*3//2,width),np.uint8)
        source[:height]=96;source[height:,0::2]=38;source[height:,1::2]=221
        scratch=np.empty((6*3//2,8),np.uint8);preview=np.empty((6,8,3),np.uint8)
        workers.resize_nv12_preview(cv2,source,width,height,preview,scratch)
        self.assertTrue(np.all(scratch[:6]==96))
        self.assertTrue(np.all(scratch[6:,0::2]==38))
        self.assertTrue(np.all(scratch[6:,1::2]==221))
        expected=cv2.cvtColor(source,cv2.COLOR_YUV2BGR_NV12)[0,0]
        np.testing.assert_array_equal(preview,np.broadcast_to(expected,preview.shape))

    def test_two_consumers_can_draw_without_changing_their_shared_frame(self):
        shared=SharedFrames(mp.get_context('spawn'),16,12,9,3,consumers=['yolov8n','yolov8s'])
        self.assertEqual((shared.pw%2,shared.ph%2),(0,0))
        slot=shared.reserve(0)
        for value in slot['arrays'].values():value.fill(42)
        shared.commit(slot,1.,2.,1.,0,0,.1)
        first=shared.consume('yolov8n',-1,threading.Event())
        second=shared.consume('yolov8s',-1,threading.Event())
        first['preview'].fill(255)
        self.assertTrue(np.all(second['preview']==42))
        self.assertTrue(np.all(slot['arrays']['preview']==42))
        shared.release(first);shared.release(second)
        self.assertEqual(sum(shared.refs),0)


class SixWorkerTests(unittest.TestCase):
    def run_hand(self,observed_cpu):
        from mediapi_hand import hand_pipeline
        shared=SharedFrames(mp.get_context('spawn'),16,12,8,3,consumers=['mediapi_2'])
        slot=shared.reserve(0)
        for value in slot['arrays'].values():value.fill(42)
        shared.commit(slot,1.,2.,1.,0,0,.1)
        stop=threading.Event();events=queue.Queue();calls=[]
        binding={'verified':True,'observed_cpus':[observed_cpu]}
        class Hand:
            palm=SimpleNamespace(binding=binding)
            landmark=SimpleNamespace(binding=binding)
            landmark_batch=SimpleNamespace(binding=binding)
            def process(self,frame):
                calls.append(('process',frame.shape,frame.flags.writeable))
                raise RuntimeError('expected hand failure')
            def close(self):calls.append(('close',))
        def create(*args,**kwargs):
            calls.append(('create',kwargs['affinity']))
            return Hand()
        cfg={'mediapi_2':{'models':'fake','intra_threads':1,'ep_affinity':'15',
            'detection_confidence':.5,'presence_confidence':.5,'tracking':True,
            'recheck_interval':3,'nms_iou':.3,'association_iou':.5,
            'cpu_optimization':True,'landmark_overlap':True,'landmark_batch':True},
            'routes':{'mediapi_2':'camera2'},'display':{'enabled':False},
            'metrics':{'report_interval_s':.01}}
        with tempfile.TemporaryDirectory() as directory,patch.object(workers,'bind_cpu'), \
             patch.object(workers,'load_library',return_value=SimpleNamespace()) as library, \
             patch.object(hand_pipeline,'HandPipeline',side_effect=create):
            workers.model_worker('mediapi_2',cfg,shared,stop,events,directory,'camera2')
            library.assert_called_once_with('libhand_ort.so')
            self.assertTrue(Path(directory,'mediapi_2.csv').exists() or observed_cpu!=15)
        messages=[]
        while not events.empty():messages.append(events.get())
        self.assertEqual(sum(shared.refs),0)
        self.assertIn(('create','15'),calls)
        self.assertIn(('close',),calls)
        return calls,messages

    def test_second_hand_worker_uses_bgr_and_checks_ep15(self):
        calls,messages=self.run_hand(15)
        self.assertIn(('process',(12,16,3),False),calls)
        ready=[m for m in messages if m['kind']=='ready']
        self.assertEqual(len(ready),1)
        self.assertEqual((ready[0]['name'],ready[0]['model_type'],ready[0]['source']),('mediapi_2','mediapi','camera2'))
        self.assertTrue(any('expected hand failure' in m.get('error','') for m in messages))

    def test_second_hand_worker_rejects_ep11_before_consuming(self):
        calls,messages=self.run_hand(11)
        self.assertFalse(any(c[0]=='process' for c in calls))
        self.assertTrue(any('differs from [15]' in m.get('error','') for m in messages))

    def test_second_yolo_worker_rejects_wrong_core_and_closes_model(self):
        shared=SharedFrames(mp.get_context('spawn'),16,12,8,3,consumers=['yolov8n_2'])
        stop=threading.Event();events=queue.Queue();closed=[]
        lib=SimpleNamespace(yolo_create=Function(lambda *args:101),yolo_run=Function(lambda *args:0),
            yolo_error=Function(lambda:b'fake error'),yolo_close=Function(lambda h:closed.append(h)))
        cfg={'yolov8n_2':{'model':'fake','intra_threads':1,'ep_affinity':'12','conf':.25},
            'display':{'enabled':False},'metrics':{'report_interval_s':.01}}
        with tempfile.TemporaryDirectory() as directory,patch.object(workers,'bind_cpu'), \
             patch.object(workers,'load_library',return_value=lib), \
             patch.object(workers,'verify_yolo',return_value={'verified':True,'observed_cpus':[8]}):
            workers.model_worker('yolov8n_2',cfg,shared,stop,events,directory,'camera2')
        messages=[]
        while not events.empty():messages.append(events.get())
        self.assertEqual(closed,[101])
        self.assertTrue(any('differs from [12]' in m.get('error','') for m in messages))
        self.assertFalse(any(m['kind']=='ready' for m in messages))


if __name__=='__main__':unittest.main()
