"""Native crop must preserve model input pixels and batch-buffer ownership."""
import math
import unittest

import cv2
import numpy as np

from mediapi_hand.hand_pipeline import CropBuffer, crop_tensor
from mediapi_hand.native_preprocess import crop_function


@unittest.skipUnless(crop_function() is not None, 'native crop library not built')
class NativeCropTests(unittest.TestCase):
    def test_native_matches_reference_on_rotated_and_outside_rois(self):
        cv2.setNumThreads(1)
        rng = np.random.default_rng(20261111)
        for height, width in [(5, 7), (240, 320), (720, 1280), (900, 500)]:
            source = rng.integers(0, 256, (height, width+11, 3), dtype=np.uint8)
            frame = source[:, :width]  # Exercise a padded input row stride.
            for size in [192, 224]:
                scratch = CropBuffer(size)
                self.assertIsNotNone(scratch.native_crop)
                for angle in [0, .1, -math.pi/3, math.pi/2]:
                    for border in [cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE]:
                        for center in [(.4, .7), (-.2, 1.1)]:
                            roi = (width*center[0], height*center[1],
                                   max(width, height)*1.3, angle)
                            with self.subTest(shape=frame.shape, size=size, angle=angle,
                                              border=border, center=center):
                                expected = crop_tensor(frame, roi, size, border)
                                actual = scratch.sample(frame, roi, border)
                                np.testing.assert_array_equal(actual.view(np.uint32),
                                                              expected.view(np.uint32))

    def test_batch_slice_writes_do_not_touch_other_hand_or_guards(self):
        batch = np.full((4, 224, 224, 3), -123, np.float32)
        first, second = CropBuffer(224), CropBuffer(224)
        first.tensor, second.tensor = batch[1], batch[2]
        frame = np.arange(240*320*3, dtype=np.uint8).reshape(240, 320, 3)
        roi = (160., 120., 200., .17)
        expected = crop_tensor(frame, roi, 224, cv2.BORDER_REPLICATE)
        first.sample(frame, roi, cv2.BORDER_REPLICATE)
        np.testing.assert_array_equal(batch[1], expected)
        self.assertTrue(np.all(batch[[0, 2, 3]] == -123))
        second.sample(255-frame, roi, cv2.BORDER_REPLICATE)
        np.testing.assert_array_equal(batch[1], expected)
        self.assertTrue(np.all(batch[[0, 3]] == -123))

    def test_noncontiguous_pixel_views_use_identical_fallback(self):
        frame = np.arange(60*80*3, dtype=np.uint8).reshape(60, 80, 3)
        scratch = CropBuffer(192)
        for view in [frame[:, ::2], frame[::-1], frame[:, :, ::-1]]:
            roi = (20., 30., 55., -.2)
            expected = crop_tensor(view, roi, 192)
            np.testing.assert_array_equal(scratch.sample(view, roi), expected)


if __name__ == '__main__':
    unittest.main()
