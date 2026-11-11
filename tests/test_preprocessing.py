"""Exact tensor and ownership contracts for optional CPU preprocessing."""
import importlib.util
import math
import sys
from types import SimpleNamespace
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mediapi_hand import hand_pipeline as candidate


def load_baseline():
    path = Path(__file__).resolve().parent/'fixtures/hand_pipeline_reference.py'
    spec = importlib.util.spec_from_file_location('preprocessing_baseline', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeModel:
    def __init__(self, path, *_):
        self.landmarks = 'landmarks' in str(path)
        self.inputs = []

    def __call__(self, tensor):
        self.inputs.append(tensor.copy())
        if self.landmarks:
            points = np.array([[112+(i%4-1.5)*16, 175-(i//4)*24, i*.03]
                               for i in range(21)], np.float32)
            points[0, :2] = [112, 180]
            points[5, :2] = [80, 105]
            points[9, :2] = [112, 90]
            points[13, :2] = [144, 105]
            return [points.reshape(1, 63), np.array([[.95]], np.float32),
                    np.array([[.9]], np.float32), points.reshape(1, 63)*.001]
        raw = np.zeros((1, 2016, 18), np.float32)
        logits = np.full((1, 2016, 1), -20, np.float32)
        index = (12*24+12)*2
        raw[0, index, :4] = [0, 0, 60, 65]
        raw[0, index, 4:] = np.array([[0, 23], [-15, -8], [0, -20],
                                    [15, -8], [20, 0], [-20, 0], [0, 0]]).reshape(-1)
        logits[0, index, 0] = 8
        return [raw, logits]

    def close(self):
        pass


class TensorTests(unittest.TestCase):
    def test_reused_warp_is_bit_identical(self):
        rng = np.random.default_rng(77)
        for height, width in [(240, 320), (720, 1280), (900, 500), (5, 7)]:
            frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            for size in [192, 224]:
                scratch = candidate.CropBuffer(size)
                for angle in [0, .1, -math.pi/3, math.pi/2]:
                    for border in [cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE]:
                        roi = (width*.4, height*.7, max(width, height)*1.3, angle)
                        expected = candidate.crop_tensor(frame, roi, size, border)
                        actual = scratch.sample(frame, roi, border)
                        np.testing.assert_array_equal(actual, expected)
                        self.assertTrue(actual.flags.c_contiguous)

    def test_open_leases_cannot_overwrite_each_other(self):
        pipeline = candidate.HandPipeline.__new__(candidate.HandPipeline)
        pipeline._palm_buffers = candidate.PalmBufferPool(capacity=2)
        first = pipeline.prepare_palm(np.zeros((100, 120, 3), np.uint8))
        second = pipeline.prepare_palm(np.full((100, 120, 3), 255, np.uint8))
        first_copy, second_copy = first.tensor.copy(), second.tensor.copy()
        np.testing.assert_array_equal(first.tensor, first_copy)
        self.assertFalse(np.shares_memory(first.tensor, second.tensor))
        with self.assertRaisesRegex(RuntimeError, 'exhausted'):
            pipeline.prepare_palm(np.ones((100, 120, 3), np.uint8))
        pipeline.release_prepared(first)
        pipeline.release_prepared(first)
        with self.assertRaisesRegex(RuntimeError, 'released'):
            _ = first.tensor
        third = pipeline.prepare_palm(np.full((100, 120, 3), 123, np.uint8))
        np.testing.assert_array_equal(second.tensor, second_copy)
        pipeline.release_prepared(second)
        pipeline.release_prepared(third)
        self.assertEqual(pipeline._palm_buffers.created, 2)
        self.assertEqual(len(pipeline._palm_buffers._available), 2)

    def test_failed_prepare_returns_lease(self):
        pipeline = candidate.HandPipeline.__new__(candidate.HandPipeline)
        pipeline._palm_buffers = candidate.PalmBufferPool(capacity=1)
        with patch.object(candidate.CropBuffer, 'sample', side_effect=ValueError('bad frame')):
            with self.assertRaises(ValueError):
                pipeline.prepare_palm(np.zeros((5, 5, 3), np.uint8))
        lease = pipeline.prepare_palm(np.zeros((5, 5, 3), np.uint8))
        pipeline.release_prepared(lease)
        self.assertEqual(pipeline._palm_buffers.created, 1)


class PipelineTests(unittest.TestCase):
    def test_fake_model_results_and_schedule_match_original(self):
        baseline = load_baseline()
        rng = np.random.default_rng(99)
        for max_hands in [1, 2]:
            for interval in [1, 3]:
                with self.subTest(max_hands=max_hands, interval=interval), \
                     patch.object(baseline, 'ONNXModel', FakeModel), \
                     patch.object(candidate, 'ONNXModel', FakeModel), \
                     patch.dict(sys.modules, {'mediapi_hand.ort_native': SimpleNamespace(Model=FakeModel)}):
                    old = baseline.HandPipeline('fake', max_hands=max_hands, recheck_interval=interval)
                    new = candidate.HandPipeline('fake', max_hands=max_hands,
                                                  recheck_interval=interval, cpu_optimization=True)
                    for i in range(12):
                        frame = rng.integers(0, 256, (200, 320, 3), dtype=np.uint8)
                        a, old_stats = old.process(frame)
                        lease = new.prepare_palm(frame)
                        try:
                            b, stats = new.process(frame, prepared_palm=lease)
                        finally:
                            new.release_prepared(lease)
                        self.assertEqual(old_stats['palm_runs'], stats['palm_runs'])
                        self.assertEqual(old_stats['landmark_runs'], stats['landmark_runs'])
                        self.assertEqual(len(a), len(b))
                        for x, y in zip(a, b):
                            np.testing.assert_array_equal(x['points'], y['points'])
                            np.testing.assert_array_equal(x['world'], y['world'])
                            self.assertEqual(x['label'], y['label'])
                        for key in ['preprocess_ms', 'postprocess_ms', 'ep_wall_ms']:
                            self.assertGreaterEqual(stats[key], 0)
                    for model in ['palm', 'landmark']:
                        before, after = getattr(old, model).inputs, getattr(new, model).inputs
                        self.assertEqual(len(before), len(after))
                        for x, y in zip(before, after):
                            np.testing.assert_array_equal(x, y)

    def test_shape_mismatch_fails_before_model_invocation(self):
        with patch.object(candidate, 'ONNXModel', FakeModel), \
                     patch.dict(sys.modules, {'mediapi_hand.ort_native': SimpleNamespace(Model=FakeModel)}):
            pipeline = candidate.HandPipeline('fake', cpu_optimization=True)
            frame = np.zeros((100, 120, 3), np.uint8)
            lease = pipeline.prepare_palm(frame)
            try:
                with self.assertRaisesRegex(ValueError, 'shape differs'):
                    pipeline.process(np.zeros((50, 120, 3), np.uint8), lease)
            finally:
                pipeline.release_prepared(lease)
            self.assertFalse(pipeline.palm.inputs)


if __name__ == '__main__':
    unittest.main()
