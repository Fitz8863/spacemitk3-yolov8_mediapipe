"""Bounded FIFO for files and one-pending-frame mailboxes for live sources."""
from collections import deque
import threading
import time

from .runtime_workers import bind_x100

END = object()


class PacketQueue:
    """Closing preserves queued data; cancellation explicitly drains ownership."""
    def __init__(self, capacity, latest=False, dropped=None):
        self.capacity = 1 if latest else capacity
        self.latest = latest
        self.dropped = dropped
        self.items = deque()
        self.closed = False
        self.cancelled = False
        self.condition = threading.Condition()

    def put(self, packet):
        replaced = None
        with self.condition:
            while len(self.items) >= self.capacity and not self.latest and not self.closed and not self.cancelled:
                self.condition.wait()
            if self.closed or self.cancelled:
                return False
            if self.latest and self.items:
                replaced = self.items.popleft()
            self.items.append(packet)
            self.condition.notify_all()
        if replaced is not None and self.dropped:
            self.dropped(replaced)
        return True

    def get(self):
        with self.condition:
            while not self.items and not self.closed and not self.cancelled:
                self.condition.wait()
            if self.cancelled:
                return END
            if self.items:
                packet = self.items.popleft()
                self.condition.notify_all()
                return packet
            return END

    def finish(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def cancel(self):
        with self.condition:
            self.cancelled = True
            packets = list(self.items)
            self.items.clear()
            self.condition.notify_all()
        return packets

    def qsize(self):
        with self.condition:
            return len(self.items)


class VideoStream:
    def __init__(self, source, pipeline, start_frame=0, max_frames=0, depth=1,
                 camera_queue_policy='latest', cpu_optimization=False, cpu_affinity=True):
        if camera_queue_policy not in ['latest', 'fifo']:
            raise ValueError('camera_queue_policy must be latest or fifo')
        if depth < 1:
            raise ValueError('depth must be positive')
        self.source = source
        self.pipeline = pipeline
        self.start_frame = start_frame
        self.max_frames = max_frames
        self.policy = camera_queue_policy if source.live else 'fifo'
        self.cpu_optimization = cpu_optimization
        self.cpu_affinity = cpu_affinity
        self.cancelled = threading.Event()
        self.error = None
        self.eof = False
        self.decoded_count = 0
        self.inferred_count = 0
        self.delivered_count = 0
        self.drop_before_inference = 0
        self.drop_before_display = 0
        self.cancelled_before_inference = 0
        self.cancelled_before_display = 0
        self.workers = {}
        self.inference_totals = dict(frames_with_hands=0, total_hands=0, palm_runs=0,
                                     landmark_runs=0, stage_sum_ms={})
        self.status_lock = threading.Lock()
        latest = self.policy == 'latest'
        self.decoded = PacketQueue(depth, latest=latest, dropped=self._drop_input)
        self.inferred = PacketQueue(depth, latest=latest, dropped=self._drop_output)
        self.decode_thread = threading.Thread(target=self._decode, name='video-decode', daemon=True)
        self.infer_thread = threading.Thread(target=self._infer, name='hand-infer', daemon=True)
        self.started_at = None
        self.completed_at = None

    def _release(self, packet):
        prepared = packet.pop('prepared_palm', None)
        if prepared is not None:
            self.pipeline.release_prepared(prepared)

    def _drop_input(self, packet):
        self._release(packet)
        with self.status_lock:
            self.drop_before_inference += 1

    def _drop_output(self, packet):
        with self.status_lock:
            self.drop_before_display += 1

    def _enter_worker(self, stage):
        affinity = bind_x100(self.cpu_affinity)
        with self.status_lock:
            self.workers[stage] = dict(affinity=affinity, cpu_s=0.0, wall_s=0.0)
        return time.thread_time(), time.perf_counter()

    def _leave_worker(self, stage, start):
        with self.status_lock:
            self.workers[stage].update(cpu_s=time.thread_time()-start[0],
                                       wall_s=time.perf_counter()-start[1])

    def _fail(self, error):
        if self.error is None:
            self.error = error
        self._cancel_pending()

    def _cancel_pending(self):
        self.cancelled.set()
        inputs = self.decoded.cancel()
        outputs = self.inferred.cancel()
        for packet in inputs:
            self._release(packet)
        with self.status_lock:
            self.cancelled_before_inference += len(inputs)
            self.cancelled_before_display += len(outputs)

    def _decode(self):
        start = self._enter_worker('decode_prepare')
        packet = None
        try:
            index = 0
            while not self.cancelled.is_set():
                begin = time.perf_counter()
                ok, frame = self.source.read()
                captured_at = time.perf_counter()
                if not ok:
                    if self.source.live:
                        raise RuntimeError(f'摄像头读取失败：{self.source.location}；请检查连接和占用')
                    self.eof = True
                    break
                with self.status_lock:
                    self.decoded_count += 1
                packet = dict(frame_index=self.start_frame+index, frame=frame,
                              source_pts_ms=self.source.timestamp_ms(), decode_ms=(captured_at-begin)*1000,
                              captured_at=captured_at, decoded_at=captured_at,
                              preparation_ms=0.0, preparation_cpu_ms=0.0)
                if self.cpu_optimization:
                    before = time.perf_counter()
                    cpu_before = time.thread_time()
                    prepared = self.pipeline.prepare_palm(frame)
                    packet['prepared_palm'] = prepared
                    packet['preparation_ms'] = (time.perf_counter()-before)*1000
                    packet['preparation_cpu_ms'] = (time.thread_time()-cpu_before)*1000
                packet['prepared_at'] = time.perf_counter()
                if not self.decoded.put(packet):
                    self._release(packet)
                    packet = None
                    break
                packet = None  # Ownership transferred to the mailbox.
                index += 1
                if self.max_frames and index >= self.max_frames:
                    break
            self.decoded.finish()
        except Exception as exc:
            if packet is not None:
                self._release(packet)
            self._fail(exc)
        finally:
            self._leave_worker('decode_prepare', start)

    def _infer(self):
        start = self._enter_worker('inference')
        packet = None
        try:
            while not self.cancelled.is_set():
                packet = self.decoded.get()
                if packet is END:
                    packet = None
                    break
                inference_start = time.perf_counter()
                packet['inference_started_at'] = inference_start
                packet['capture_to_inference_ms'] = (inference_start-packet['captured_at'])*1000
                packet['input_queue_wait_ms'] = (inference_start-packet['prepared_at'])*1000
                cpu_before = time.thread_time()
                try:
                    prepared = packet.get('prepared_palm')
                    if prepared is not None:
                        hands, stats = self.pipeline.process(packet['frame'], prepared_palm=prepared)
                    else:
                        hands, stats = self.pipeline.process(packet['frame'])
                finally:
                    self._release(packet)
                finished = time.perf_counter()
                packet['inference_completed_at'] = finished
                packet['inference_cpu_ms'] = (time.thread_time()-cpu_before)*1000
                packet.update(hands=hands, stats=stats)
                with self.status_lock:
                    self.inferred_count += 1
                    self.inference_totals["frames_with_hands"] += bool(hands)
                    self.inference_totals["total_hands"] += len(hands)
                    self.inference_totals["palm_runs"] += stats.get("palm_runs", 0)
                    self.inference_totals["landmark_runs"] += stats.get("landmark_runs", 0)
                    for key, value in stats.items():
                        if key.endswith("_ms"):
                            totals = self.inference_totals["stage_sum_ms"]
                            totals[key] = totals.get(key, 0.0)+value
                if not self.inferred.put(packet):
                    with self.status_lock:
                        self.cancelled_before_display += 1
                    packet = None
                    break
                packet = None
            self.inferred.finish()
            self.completed_at = time.perf_counter()
        except Exception as exc:
            if packet is not None:
                self._release(packet)
            self._fail(exc)
        finally:
            self._leave_worker('inference', start)

    def start(self):
        self.started_at = time.perf_counter()
        try:
            self.decode_thread.start()
            self.infer_thread.start()
        except BaseException:
            self.close()
            raise

    def read(self):
        packet = self.inferred.get()
        if self.error:
            raise RuntimeError(str(self.error)) from self.error
        if packet is not END:
            packet['display_dequeued_at'] = time.perf_counter()
            packet['output_queue_wait_ms'] = (packet['display_dequeued_at']-packet['inference_completed_at'])*1000
            with self.status_lock:
                self.delivered_count += 1
        return packet

    def status_dict(self):
        with self.status_lock:
            return dict(camera_queue_policy=self.policy, captured_frames=self.decoded_count,
                        inferred_frames=self.inferred_count, delivered_frames=self.delivered_count,
                        drop_before_inference=self.drop_before_inference,
                        drop_before_display=self.drop_before_display,
                        cancelled_before_inference=self.cancelled_before_inference,
                        cancelled_before_display=self.cancelled_before_display,
                        workers={k: dict(v) for k, v in self.workers.items()},
                        inference_totals={**self.inference_totals,
                            "stage_sum_ms": dict(self.inference_totals["stage_sum_ms"])})

    def close(self, timeout=10):
        self._cancel_pending()
        workers = [self.decode_thread, self.infer_thread]
        try:
            for worker in workers:
                if worker.ident is not None:
                    worker.join(timeout=timeout)
        finally:
            self.source.close()
        for worker in workers:
            if worker.ident is not None and worker.is_alive():
                worker.join(timeout=1)
        if any(worker.is_alive() for worker in workers):
            raise RuntimeError('输入工作线程退出超时；程序将结束并释放设备')
