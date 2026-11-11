"""Contract tests for configuration, capture ownership and bounded frame transport."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from mediapi_hand.configuration import DEFAULTS, load_config, source_type, validate_config
from mediapi_hand.input_source import InputSource
from mediapi_hand.main import Timing, run_pass
from mediapi_hand.hand_pipeline import HandPipeline, make_anchors
from mediapi_hand.stream_pipeline import END, VideoStream


class ConfigurationTests(unittest.TestCase):
    def test_existing_config_aliases_and_cli_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'config.json'
            path.write_text(json.dumps({'video': 'clip.avi', 'display': False, 'intra_threads': 2,
                                        'ep_affinity': '14;15'}))
            config = load_config(path, {'input': '/dev/video1', 'display_enabled': True})
        self.assertEqual(config['input'], '/dev/video1')
        self.assertTrue(config['display_enabled'])
        self.assertEqual(config['threads'], 2)
        self.assertEqual(source_type(config), 'camera')

    def test_input_source_detection_and_explicit_numeric_video(self):
        for value in [0, '1', '/dev/video1', '/dev/v4l/by-id/camera']:
            self.assertEqual(source_type({**DEFAULTS, 'input': value}), 'camera')
        self.assertEqual(source_type({**DEFAULTS, 'input': 'videos/a.avi'}), 'video')
        self.assertEqual(source_type({**DEFAULTS, 'input': '1', 'input_type': 'video'}), 'video')

    def test_invalid_config_values(self):
        bad = [dict(nms_iou=1), dict(threads=0), dict(affinity='14'), dict(fps=0), dict(presence_confidence=1.1),
               dict(input=True), dict(loop='false'), dict(queue_depth=0), dict(camera_fourcc='JPEGX'),
               dict(input='/dev/video1', loop=True), dict(input='/dev/video1', start_frame=1)]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_config({**DEFAULTS, **change})

    def test_unknown_and_conflicting_keys_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'config.json'
            for data in [{'fps_typo': 30}, {'input': 'a.avi', 'video': 'b.avi'}]:
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_live_statistics_memory_is_bounded(self):
        metric = Timing()
        for i in range(10000):
            metric.add(i)
        self.assertEqual(len(metric.values), 4096)
        self.assertEqual(metric.summary()['mean'], 4999.5)


class FakeCapture:
    def __init__(self, opened=True):
        self.opened = opened
        self.closed = False
        self.settings = []

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.settings.append((prop, value))
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 1280, cv2.CAP_PROP_FRAME_HEIGHT: 720,
                cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_COUNT: 8,
                cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*'MJPG')}.get(prop, 0)

    def release(self):
        self.closed = True


class InputTests(unittest.TestCase):
    def test_busy_camera_is_never_opened(self):
        with tempfile.TemporaryDirectory() as directory:
            device = Path(directory)/'camera'
            device.touch()
            config = {**DEFAULTS, 'input': str(device), 'input_type': 'camera'}
            with patch('mediapi_hand.input_source.subprocess.run', return_value=SimpleNamespace(returncode=0, stdout='1234')), \
                 patch('mediapi_hand.input_source.cv2.VideoCapture') as constructor:
                with self.assertRaisesRegex(RuntimeError, '占用'):
                    InputSource(config, directory)
                constructor.assert_not_called()

    def test_camera_properties_and_metadata(self):
        capture = FakeCapture()
        with tempfile.TemporaryDirectory() as directory:
            device = Path(directory)/'camera'
            device.touch()
            config = {**DEFAULTS, 'input': str(device), 'input_type': 'camera'}
            with patch('mediapi_hand.input_source.subprocess.run', return_value=SimpleNamespace(returncode=1, stdout='')), \
                 patch('mediapi_hand.input_source.cv2.VideoCapture', return_value=capture) as constructor:
                source = InputSource(config, directory)
                constructor.assert_called_once_with(str(device), cv2.CAP_V4L2)
                self.assertEqual([s[0] for s in capture.settings], [cv2.CAP_PROP_FOURCC,
                                 cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                 cv2.CAP_PROP_FPS, cv2.CAP_PROP_BUFFERSIZE])
                self.assertIsNone(source.frame_count)
                self.assertEqual(source.metadata()['timestamp_basis'], 'capture_monotonic')
                source.close()
                self.assertTrue(capture.closed)

    def test_video_uses_ffmpeg_and_does_not_apply_camera_mode(self):
        capture = FakeCapture()
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'clip.avi').touch()
            with patch('mediapi_hand.input_source.cv2.VideoCapture', return_value=capture) as constructor:
                source = InputSource({**DEFAULTS, 'input': 'clip.avi', 'start_frame': 3}, directory)
                constructor.assert_called_once_with(str(Path(directory, 'clip.avi')), cv2.CAP_FFMPEG)
                self.assertEqual(capture.settings, [(cv2.CAP_PROP_POS_FRAMES, 3)])
                self.assertFalse(source.live)
                source.close()

    def test_failed_camera_open_releases_capture(self):
        capture = FakeCapture(opened=False)
        with tempfile.TemporaryDirectory() as directory:
            device = Path(directory)/'camera'
            device.touch()
            with patch('mediapi_hand.input_source.subprocess.run', return_value=SimpleNamespace(returncode=1, stdout='')), \
                 patch('mediapi_hand.input_source.cv2.VideoCapture', return_value=capture):
                with self.assertRaises(RuntimeError):
                    InputSource({**DEFAULTS, 'input': str(device), 'input_type': 'camera'}, directory)
            self.assertTrue(capture.closed)


class CleanupTests(unittest.TestCase):
    def test_close_during_camera_read_defers_native_release(self):
        entered, unblock = threading.Event(), threading.Event()
        capture = FakeCapture()
        def blocking_read():
            entered.set()
            unblock.wait(timeout=2)
            return False, None
        capture.read = blocking_read
        with tempfile.TemporaryDirectory() as directory:
            device = Path(directory)/'camera'
            device.touch()
            with patch('mediapi_hand.input_source.subprocess.run', return_value=SimpleNamespace(returncode=1, stdout='')), \
                 patch('mediapi_hand.input_source.cv2.VideoCapture', return_value=capture):
                source = InputSource({**DEFAULTS, 'input': str(device), 'input_type': 'camera'}, directory)
                worker = threading.Thread(target=source.read)
                worker.start()
                self.assertTrue(entered.wait(timeout=1))
                source.close()
                self.assertFalse(capture.closed, 'native release must not overlap native read')
                unblock.set()
                worker.join(timeout=1)
                self.assertFalse(worker.is_alive())
                self.assertTrue(capture.closed)

    def test_output_setup_failure_still_closes_source(self):
        source = SimpleNamespace(close=unittest.mock.Mock())
        with patch('mediapi_hand.main.InputSource', return_value=source), \
             patch('mediapi_hand.main.consume_source', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                run_pass(None, DEFAULTS.copy(), None, 0, 0)
        source.close.assert_called_once()

    def test_degenerate_palm_box_cannot_create_empty_nms_group(self):
        pipeline = HandPipeline.__new__(HandPipeline)
        pipeline.anchors = make_anchors()
        pipeline.max_hands = 2
        pipeline.detection_confidence = .5
        pipeline.nms_iou = .3
        boxes = np.zeros((1, 2016, 18), np.float32)
        logits = np.full((1, 2016, 1), -20, np.float32)
        logits[0, 0, 0] = 20
        pipeline.palm = lambda _: (boxes, logits)
        rois, _ = pipeline.palms(np.zeros((192, 192, 3), np.uint8))
        self.assertEqual(len(rois), 1)

    def test_partial_thread_start_failure_cancels_started_worker(self):
        source = FakeSource(count=1000)
        stream = VideoStream(source, FakePipeline(), depth=1)
        with patch.object(stream.infer_thread, 'start', side_effect=RuntimeError('cannot start')):
            with self.assertRaisesRegex(RuntimeError, 'cannot start'):
                stream.start()
        self.assertFalse(stream.decode_thread.is_alive())
        self.assertTrue(source.closed)


class FakeSource:
    def __init__(self, live=False, count=5):
        self.live = live
        self.count = count
        self.index = 0
        self.location = '/dev/test'
        self.closed = False

    def read(self):
        if self.index == self.count:
            return False, None
        frame = np.full((2, 2, 3), self.index, np.uint8)
        self.index += 1
        return True, frame

    def timestamp_ms(self):
        return self.index*10

    def close(self):
        self.closed = True


class FakePipeline:
    def process(self, frame):
        return [int(frame[0, 0, 0])], {}


class TransportTests(unittest.TestCase):
    def test_video_fifo_preserves_every_frame_and_eof(self):
        source = FakeSource(count=15)
        stream = VideoStream(source, FakePipeline(), depth=1)
        packets = []
        stream.start()
        try:
            while True:
                packet = stream.read()
                if packet is END:
                    break
                packets.append(packet)
        finally:
            stream.close()
        self.assertEqual([p['frame_index'] for p in packets], list(range(15)))
        self.assertEqual([p['hands'][0] for p in packets], list(range(15)))
        self.assertTrue(stream.eof)
        self.assertTrue(source.closed)
        self.assertEqual(stream.decoded_count, stream.inferred_count)

    def test_camera_failure_is_error_instead_of_eof(self):
        source = FakeSource(live=True, count=0)
        stream = VideoStream(source, FakePipeline())
        stream.start()
        try:
            with self.assertRaisesRegex(RuntimeError, '摄像头读取失败'):
                stream.read()
        finally:
            stream.close()
        self.assertFalse(stream.eof)
        self.assertTrue(source.closed)

    def test_cancellation_with_full_queues_releases_workers(self):
        source = FakeSource(live=True, count=100000)
        stream = VideoStream(source, FakePipeline(), depth=1)
        stream.start()
        time.sleep(.05)
        stream.close()
        self.assertFalse(stream.decode_thread.is_alive())
        self.assertFalse(stream.infer_thread.is_alive())
        self.assertTrue(source.closed)


if __name__ == '__main__':
    unittest.main()
