"""Contracts for CPU/EP overlap while keeping all EP calls serial."""
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mediapi_hand import hand_pipeline as hp


class Model:
    def __init__(self, path, *_):
        self.is_palm = 'landmarks' not in str(path)
        self.inputs = []
        self.closed = False

    def __call__(self, tensor):
        self.inputs.append(tensor.copy())
        if self.is_palm:
            return np.zeros((1,2016,18),np.float32), np.full((1,2016,1),-20,np.float32)
        raw=np.zeros((1,63),np.float32)
        raw.reshape(21,3)[:,:2]=[(85+(i%4)*9,60+(i//4)*21) for i in range(21)]
        return raw, np.array([[.95]],np.float32), np.array([[.9]],np.float32), np.zeros((1,63),np.float32)

    def close(self):
        self.closed=True


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.patches=[patch.object(hp,'ONNXModel',Model),
                      patch.dict('sys.modules', {'mediapi_hand.ort_native':SimpleNamespace(Model=Model)})]
        for p in self.patches:p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])
        self.frame=np.full((240,320,3),123,np.uint8)
        self.rois=[(90.,120.,160.,.1),(230.,120.,160.,-.1)]

    def pipeline(self, overlap):
        p=hp.HandPipeline(Path('fake'),backend='onnx',cpu_optimization=True,landmark_overlap=overlap)
        self.addCleanup(p.close)
        return p

    def test_tracked_crop_overlaps_palm_and_keeps_ep_serial(self):
        p=self.pipeline(True);p.rois=self.rois[:1]
        entered, cropped=threading.Event(),threading.Event()
        original_palm=p.palm.__call__
        class BlockingPalm:
            def __call__(_, tensor):
                entered.set()
                if not cropped.wait(1):raise RuntimeError('tracked crop waited for palm EP')
                return original_palm(tensor)
            def close(_):pass
        p.palm=BlockingPalm()
        sample=hp.CropBuffer.sample
        def observe_crop(scratch,*args,**kwargs):
            if scratch.size==224:
                self.assertTrue(entered.wait(1))
                cropped.set()
            return sample(scratch,*args,**kwargs)
        with patch.object(hp.CropBuffer,'sample',observe_crop):
            hands,stats=p.process(self.frame)
        self.assertEqual(len(hands),1)
        self.assertEqual(stats['palm_runs'],1)
        self.assertEqual(stats['landmark_runs'],1)
        self.assertTrue(cropped.is_set())

    def test_serial_and_overlap_outputs_and_schedule_match(self):
        for initial in ([],self.rois[:1],self.rois):
            a,b=self.pipeline(False),self.pipeline(True)
            a.rois=initial.copy();b.rois=initial.copy()
            for _ in range(5):
                ah,at=a.process(self.frame);bh,bt=b.process(self.frame)
                self.assertEqual([at['palm_runs'],at['landmark_runs']], [bt['palm_runs'],bt['landmark_runs']])
                self.assertEqual(len(ah),len(bh))
                for x,y in zip(ah,bh):
                    for key in ('points','world'):np.testing.assert_array_equal(x[key],y[key])
                    for key in ('roi','label','presence','handedness_score'):self.assertEqual(x[key],y[key])
            for which in ('palm','landmark'):
                x,y=getattr(a,which).inputs,getattr(b,which).inputs
                self.assertEqual(len(x),len(y))
                for xx,yy in zip(x,y):np.testing.assert_array_equal(xx,yy)

    def test_one_landmark_ep_at_a_time_and_owned_inputs(self):
        p=self.pipeline(True);p.rois=self.rois.copy()
        original=p.landmark.__call__; calls=[];lock=threading.Lock(); active=0
        def run(tensor):
            nonlocal active
            with lock:
                active+=1;self.assertEqual(active,1)
            saved=tensor.copy()
            out=original(tensor)
            np.testing.assert_array_equal(tensor,saved)
            calls.append(threading.get_native_id())
            with lock:active-=1
            return out
        class Callable:
            def __call__(_,tensor):return run(tensor)
            def close(_):pass
        p.landmark=Callable()
        hands,stats=p.process(self.frame)
        self.assertEqual(len(hands),2)
        self.assertEqual(stats['landmark_runs'],2)
        self.assertEqual(len(set(calls)),1)
        self.assertNotEqual(calls[0],threading.get_native_id())

    def test_second_crop_during_first_ep_and_first_post_during_second_ep(self):
        p=self.pipeline(True);p.rois=self.rois.copy()
        entered,prepared=threading.Event(),threading.Event()
        second_entered,post_done=threading.Event(),threading.Event()
        original=p.landmark.__call__;calls=0
        class Blocking:
            def __call__(_,tensor):
                nonlocal calls
                calls+=1
                if calls==1:
                    entered.set()
                    if not prepared.wait(1):raise RuntimeError('second crop blocked on first EP')
                else:
                    second_entered.set()
                    if not post_done.wait(1):raise RuntimeError('postprocessing blocked on second EP')
                return original(tensor)
            def close(_):pass
        p.landmark=Blocking()
        sample=hp.CropBuffer.sample
        def observe_crop(scratch,*args,**kwargs):
            if scratch is p._landmark_buffers[1]:
                self.assertTrue(entered.wait(1));prepared.set()
            return sample(scratch,*args,**kwargs)
        post=p._landmark_result
        def observe_post(*args,**kwargs):
            if not post_done.is_set():
                self.assertTrue(second_entered.wait(1));post_done.set()
            return post(*args,**kwargs)
        with patch.object(hp.CropBuffer,'sample',observe_crop), \
             patch.object(p,'_landmark_result',observe_post):
            hands,stats=p.process(self.frame)
        self.assertEqual(len(hands),2)
        self.assertGreater(stats['cpu_ep_overlap_ms'],0)
        self.assertTrue(prepared.is_set() and post_done.is_set())

    def test_crop_error_drains_ep_before_close(self):
        p=self.pipeline(True);p.rois=self.rois.copy()
        with patch.object(hp.CropBuffer,'sample',side_effect=ValueError('crop failed')):
            with self.assertRaisesRegex(ValueError,'crop failed'):p.process(self.frame)
        p.close();p.close()
        self.assertTrue(p.landmark.closed)

    def test_ep_error_propagates_and_executor_closes(self):
        p=self.pipeline(True);p.rois=self.rois.copy()
        class Failing:
            def __call__(_,tensor):raise RuntimeError('EP failed')
            def close(_):pass
        p.landmark=Failing()
        with self.assertRaisesRegex(RuntimeError,'EP failed'):p.process(self.frame)
        p.close();p.close()
        self.assertFalse(any(t.name.startswith('hand-ep') and t.is_alive() for t in threading.enumerate()))


if __name__=='__main__':unittest.main()
