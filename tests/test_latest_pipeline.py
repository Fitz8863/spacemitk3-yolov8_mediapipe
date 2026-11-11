"""Latest-frame transport contracts and paced, controlled-overload regression."""
import json
import threading
import time
import unittest

import numpy as np

from mediapi_hand.stream_pipeline import END, PacketQueue, VideoStream


class Source:
    def __init__(self, count=30, live=True, period=0):
        self.count, self.live, self.period = count, live, period
        self.index, self.closed = 0, False
        self.location = 'synthetic://30fps'
        self.next_time = time.perf_counter()

    def read(self):
        if self.index >= self.count:
            return False, None
        self.next_time += self.period
        time.sleep(max(0, self.next_time-time.perf_counter()))
        frame = np.full((1, 1, 3), self.index, np.int64)
        self.index += 1
        return True, frame

    def timestamp_ms(self):
        return self.index*self.period*1000

    def close(self):
        self.closed = True


class Pipeline:
    def __init__(self, delay=0):
        self.delay = delay
        self.prepared, self.released, self.processed = [], [], []

    def prepare_palm(self, frame):
        lease = {'index': int(frame[0, 0, 0]), 'released': False}
        self.prepared.append(lease)
        return lease

    def release_prepared(self, lease):
        if lease['released']:
            raise AssertionError('double prepared release')
        lease['released'] = True
        self.released.append(lease['index'])

    def process(self, frame, prepared_palm=None):
        index = int(frame[0, 0, 0])
        if prepared_palm:
            assert prepared_palm['index'] == index
            assert not prepared_palm['released']
        time.sleep(self.delay)
        if prepared_palm:
            assert not prepared_palm['released'], 'in-flight input was overwritten'
        self.processed.append(index)
        return [index], {}


def collect(stream, display_delay=0):
    packets = []
    stream.start()
    try:
        while True:
            packet = stream.read()
            if packet is END:
                break
            if display_delay:
                time.sleep(display_delay)
            packets.append(packet)
    finally:
        stream.close()
    return packets


class QueueTests(unittest.TestCase):
    def test_latest_finish_keeps_final_pending_packet(self):
        discarded = []
        queue = PacketQueue(99, latest=True, dropped=discarded.append)
        self.assertTrue(queue.put(1))
        self.assertTrue(queue.put(2))
        queue.finish()
        self.assertEqual(queue.capacity, 1)
        self.assertEqual(queue.get(), 2)
        self.assertIs(queue.get(), END)
        self.assertEqual(discarded, [1])
        self.assertFalse(queue.put(3))

    def test_fifo_put_wakes_on_cancel_without_accepting_packet(self):
        queue = PacketQueue(1)
        queue.put(1)
        result = []
        worker = threading.Thread(target=lambda: result.append(queue.put(2)))
        worker.start()
        time.sleep(.01)
        self.assertEqual(queue.cancel(), [1])
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [False])
        self.assertIs(queue.get(), END)


class StreamTests(unittest.TestCase):
    def test_video_forces_fifo_and_preserves_complete_source(self):
        source, pipeline = Source(count=20, live=False), Pipeline(delay=.001)
        stream = VideoStream(source, pipeline, depth=1, camera_queue_policy='latest',
                             cpu_optimization=True, cpu_affinity=False)
        packets = collect(stream, display_delay=.002)
        self.assertEqual([p['frame_index'] for p in packets], list(range(20)))
        self.assertEqual(stream.policy, 'fifo')
        self.assertEqual(stream.drop_before_inference, 0)
        self.assertEqual(stream.drop_before_display, 0)
        self.assertEqual(stream.decoded_count, 20)
        self.assertEqual(stream.inferred_count, 20)
        self.assertTrue(stream.eof)
        self.assertEqual(sorted(pipeline.released), list(range(20)))

    def test_live_latest_drops_pending_input_and_preserves_final_frame(self):
        source, pipeline = Source(count=50, live=True), Pipeline(delay=.004)
        stream = VideoStream(source, pipeline, max_frames=50, depth=8,
                             cpu_optimization=True, cpu_affinity=False)
        packets = collect(stream)
        indices = [p['frame_index'] for p in packets]
        self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual(indices[-1], 49)
        self.assertGreater(stream.drop_before_inference, 0)
        self.assertEqual(stream.decoded_count, 50)
        self.assertEqual(stream.decoded_count, stream.inferred_count+stream.drop_before_inference)
        self.assertEqual(sorted(pipeline.released), list(range(50)))
        self.assertFalse(stream.eof)
        self.assertTrue(source.closed)

    def test_latest_display_discards_pending_results_not_inflight(self):
        source, pipeline = Source(count=40, live=True, period=.001), Pipeline()
        stream = VideoStream(source, pipeline, max_frames=40, cpu_affinity=False)
        packets = collect(stream, display_delay=.01)
        self.assertGreater(stream.drop_before_display, 0)
        self.assertEqual(packets[-1]['frame_index'], 39)
        self.assertEqual(stream.inferred_count, len(packets)+stream.drop_before_display)
        self.assertGreaterEqual(len(packets), 2)

    def test_prep_and_queue_timestamps_and_cpu_stats_are_reported(self):
        stream = VideoStream(Source(count=3, live=False), Pipeline(delay=.001),
                             cpu_optimization=True, cpu_affinity=False)
        packets = collect(stream)
        for p in packets:
            self.assertLessEqual(p['captured_at'], p['prepared_at'])
            self.assertLessEqual(p['prepared_at'], p['inference_started_at'])
            self.assertLessEqual(p['inference_started_at'], p['inference_completed_at'])
            self.assertLessEqual(p['inference_completed_at'], p['display_dequeued_at'])
            self.assertNotIn('prepared_palm', p)
            self.assertGreaterEqual(p['input_queue_wait_ms'], 0)
            self.assertGreaterEqual(p['output_queue_wait_ms'], 0)
        status = stream.status_dict()
        self.assertEqual(status['captured_frames'], 3)
        for worker in status['workers'].values():
            self.assertGreaterEqual(worker['cpu_s'], 0)
            self.assertGreater(worker['wall_s'], 0)
            self.assertFalse(worker['affinity']['applied'])

    def test_cancellation_returns_all_prepared_leases(self):
        source, pipeline = Source(count=10000, live=True), Pipeline(delay=.003)
        stream = VideoStream(source, pipeline, cpu_optimization=True, cpu_affinity=False)
        stream.start()
        time.sleep(.025)
        stream.close()
        self.assertEqual(len(pipeline.prepared), len(pipeline.released))
        self.assertTrue(all(item['released'] for item in pipeline.prepared))
        self.assertFalse(stream.decode_thread.is_alive())
        self.assertFalse(stream.infer_thread.is_alive())

    def test_worker_error_releases_inflight_and_pending_inputs(self):
        class Failing(Pipeline):
            def process(self, frame, prepared_palm=None):
                time.sleep(.01)
                raise RuntimeError('inference failed')
        source, pipeline = Source(count=100, live=True), Failing()
        stream = VideoStream(source, pipeline, max_frames=100, cpu_optimization=True, cpu_affinity=False)
        stream.start()
        try:
            with self.assertRaisesRegex(RuntimeError, 'inference failed'):
                stream.read()
        finally:
            stream.close()
        self.assertEqual(len(pipeline.prepared), len(pipeline.released))

    def test_latest_lowers_p95_queue_latency_in_fixed_30fps_overload(self):
        results = {}
        for policy in ['fifo', 'latest']:
            source, pipeline = Source(count=24, live=True, period=1/30), Pipeline(delay=.055)
            stream = VideoStream(source, pipeline, max_frames=24, camera_queue_policy=policy,
                                 cpu_affinity=False)
            packets = collect(stream, display_delay=.065)
            values = [(p['display_dequeued_at']-p['captured_at'])*1000 for p in packets]
            results[policy] = dict(p95_ms=float(np.percentile(values, 95)),
                                   captured=stream.decoded_count, inferred=stream.inferred_count,
                                   delivered=len(packets), before_infer=stream.drop_before_inference,
                                   before_display=stream.drop_before_display)
        self.assertLess(results['latest']['p95_ms'], results['fifo']['p95_ms']*.8)
        self.assertEqual(results['fifo']['delivered'], 24)
        self.assertGreater(results['latest']['before_infer']+results['latest']['before_display'], 0)
        print('SYNTHETIC_30FPS_OVERLOAD '+json.dumps(results))


if __name__ == '__main__':
    unittest.main()
