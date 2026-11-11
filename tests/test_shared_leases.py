"""Shared input lifetime and latest-frame behavior under slow/failing consumers."""
import csv
import ctypes
import multiprocessing as mp
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from all_app.shared import SharedFrames
from all_app import workers


def lease_child(shared,acquired,inspect_now,result):
    stop=mp.get_context('spawn').Event()
    packet=shared.consume('yolov8n',-1,stop,timeout=.01)
    acquired.set()
    if not inspect_now.wait(5):raise RuntimeError('Parent did not finish publications')
    result.put((int(packet['meta'][0]),bool(np.all(packet['tensor']==0)),
                packet['tensor'].flags.writeable))
    shared.release(packet)


class LeaseTests(unittest.TestCase):
    def setUp(self):
        self.shared=SharedFrames(mp.get_context('spawn'),16,12,8,3)
        self.stop=threading.Event()
        self.bgr=np.empty((12,16,3),np.uint8)
        self.preview=np.empty((6,8,3),np.uint8)
        self.tensor=np.empty((3,640,640),np.float32)

    def publish(self,seq):
        self.bgr.fill(seq);self.preview.fill(seq);self.tensor.fill(seq)
        return self.shared.publish(seq,self.bgr,self.preview,self.tensor,
                                   time.monotonic(),seq*33.3,1,0,0,.1)

    def consume(self,name='yolov8n',last=-1):
        return self.shared.consume(name,last,self.stop,timeout=.001)

    def test_active_lease_stays_immutable_across_new_publications(self):
        self.assertTrue(self.publish(0));packet=self.consume()
        borrowed=packet['tensor']
        self.assertFalse(borrowed.flags.writeable)
        self.assertTrue(np.shares_memory(borrowed,self.shared.arrays(packet['_lease'][0])['tensor']))
        for seq in range(1,10):self.assertTrue(self.publish(seq))
        self.assertTrue(np.all(borrowed==0))
        self.assertTrue(np.all(packet['preview']==0))
        self.shared.release(packet)
        self.assertNotIn('tensor',packet)
        self.assertEqual(sum(self.shared.refs),0)

    def test_multiple_consumers_protect_same_slot_until_last_release(self):
        self.publish(0)
        first=self.consume('yolov8n');second=self.consume('yolov8s');third=self.consume('mediapi')
        slot=first['_lease'][0]
        self.assertEqual(self.shared.refs[slot],3)
        self.shared.release(first);self.assertEqual(self.shared.refs[slot],2)
        for seq in range(1,5):self.publish(seq)
        self.assertTrue(np.all(second['tensor']==0));self.assertTrue(np.all(third['bgr']==0))
        self.shared.release(second);self.shared.release(third)
        self.assertEqual(self.shared.refs[slot],0)

    def test_all_slots_leased_skip_without_waiting_and_preserve_sequence(self):
        packets=[]
        for seq in range(3):
            self.assertTrue(self.publish(seq));packets.append(self.consume(last=seq-1))
        started=time.monotonic();self.assertFalse(self.publish(3))
        self.assertLess(time.monotonic()-started,.2)
        self.assertEqual(self.shared.latest.value,2)
        self.assertEqual(self.shared.prepared_count.value,3)
        self.assertEqual(self.shared.skipped_publish.value,1)
        self.shared.release(packets[0]);self.assertTrue(self.publish(4))
        current=self.consume(last=2)
        self.assertEqual(int(current['meta'][0]),4)
        self.assertTrue(np.all(current['tensor']==4))
        self.shared.release(current)
        for packet in packets[1:]:self.shared.release(packet)

    def test_ui_preview_has_no_shared_storage_and_survives_slot_reuse(self):
        self.publish(0);packet=self.consume()
        preview=packet['preview'];meta=packet['meta']
        self.assertFalse(np.shares_memory(preview,self.shared.arrays(packet['_lease'][0])['preview']))
        self.shared.release(packet)
        for seq in range(1,8):self.publish(seq)
        self.assertTrue(np.all(preview==0));self.assertEqual(int(meta[0]),0)

    def test_spawned_consumer_keeps_shared_input_stable(self):
        self.publish(0)
        ctx=mp.get_context('spawn')
        acquired,inspect_now,result=ctx.Event(),ctx.Event(),ctx.Queue()
        process=ctx.Process(target=lease_child,args=(self.shared,acquired,inspect_now,result))
        process.start()
        try:
            self.assertTrue(acquired.wait(5))
            for seq in range(1,12):self.assertTrue(self.publish(seq))
            inspect_now.set()
            self.assertEqual(result.get(timeout=5),(0,True,False))
            process.join(5)
            self.assertEqual(process.exitcode,0)
            self.assertEqual(sum(self.shared.refs),0)
        finally:
            inspect_now.set()
            if process.is_alive():process.terminate();process.join(5)
            result.close();result.join_thread()

    def test_failed_copy_releases_writer_reservation(self):
        with patch('all_app.shared.np.copyto',side_effect=ValueError('copy failed')):
            with self.assertRaisesRegex(ValueError,'copy failed'):self.publish(0)
        self.assertEqual(list(self.shared.refs),[0,0,0])
        self.assertEqual(self.shared.latest.value,-1)
        self.assertTrue(self.publish(1))

    def test_release_is_idempotent_for_same_packet(self):
        self.publish(0);packet=self.consume();self.shared.release(packet);self.shared.release(packet)
        self.assertEqual(sum(self.shared.refs),0)

    def test_model_exception_releases_slot_before_handle_close(self):
        self.publish(0)
        closed=[];calls=[]
        class Function:
            def __init__(self,fn):self.fn=fn
            def __call__(self,*args):return self.fn(*args)
        def fail(handle,tensor,size,*args):
            calls.append(1)
            self.assertEqual(sum(self.shared.refs),1)
            return -1
        def close(handle):
            self.assertEqual(sum(self.shared.refs),0)
            closed.append(handle)
        lib=SimpleNamespace(yolo_create=Function(lambda *a:1),
            yolo_run=Function(fail),yolo_error=Function(lambda:b'expected model failure'),
            yolo_close=Function(close))
        cv=SimpleNamespace(setNumThreads=lambda *a:None,destroyAllWindows=lambda:None)
        cfg={'yolov8n':{'model':'fake','intra_threads':1,'ep_affinity':'8','conf':.25,'classes':['person']},
             'display':{'enabled':False},'metrics':{'report_interval_s':.01}}
        events=queue.Queue()
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(workers,'load_library',return_value=lib), \
             patch.object(workers,'bind_cpu'), \
             patch.object(workers,'verify_yolo',return_value={'verified':True,'observed_cpus':[8]}), \
             patch.dict(sys.modules,{'cv2':cv}):
            workers.model_worker('yolov8n',cfg,self.shared,self.stop,events,directory)
            messages=[]
            while not events.empty():messages.append(events.get())
            errors=[r for r in messages if r['kind']=='error']
            self.assertEqual(len(calls),1);self.assertEqual(closed,[1])
            self.assertTrue(errors)
            self.assertIn('expected model failure',errors[0]['error'])
            self.assertEqual(list(self.shared.refs),[0,0,0])
            with Path(directory,'yolov8n.csv').open() as f:
                self.assertEqual(list(csv.DictReader(f)),[])

if __name__=='__main__':unittest.main()

class DirectProducerTests(unittest.TestCase):
    def test_reserved_writer_not_visible_until_commit(self):
        s=SharedFrames(mp.get_context('spawn'),16,12,8,3)
        slot=s.reserve(7)
        self.assertIsNotNone(slot)
        slot['arrays']['tensor'].fill(7)
        slot['arrays']['bgr'].fill(7)
        slot['arrays']['preview'].fill(7)
        self.assertEqual(s.latest.value,-1)
        s.commit(slot,1.,2.,1.,0,0,1.)
        p=s.consume('yolov8n',-1,threading.Event())
        self.assertTrue(np.all(p['tensor']==7));s.release(p)
    def test_aborted_reservation_never_publishes_partial_data(self):
        s=SharedFrames(mp.get_context('spawn'),16,12,8,3)
        slot=s.reserve(1);slot['arrays']['tensor'].fill(99);s.abort(slot)
        self.assertEqual(s.latest.value,-1)
        self.assertTrue(all(x==0 for x in s.refs))
