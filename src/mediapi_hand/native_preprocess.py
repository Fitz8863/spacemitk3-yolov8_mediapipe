"""Optional native preprocessing, with Python/OpenCV fallback for old builds."""
import ctypes as C
from functools import lru_cache

import numpy as np

from . import PROJECT_ROOT


@lru_cache(maxsize=1)
def crop_function():
    try:
        library = C.CDLL(str(PROJECT_ROOT/'build/libhand_ort.so'))
        function = library.hm_crop
        function.restype = C.c_int
        function.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_size_t,
                             C.c_void_p, C.c_int, C.c_int,
                             C.c_void_p, C.c_void_p, C.c_void_p]
        library.hm_crop_error.restype = C.c_char_p
        library.hm_crop_error.argtypes = []
        # Retain the library while callers hold the function pointer.
        function.library = library
        return function
    except (OSError, AttributeError):
        return None


def sample_native(function, frame, inverse, size, border, crop, rgb, tensor):
    # Row-padded BGR images are accepted. Unusual channel/column views retain
    # the existing OpenCV path rather than reinterpreting their layout.
    if (frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or
            frame.strides[2] != 1 or frame.strides[1] != 3 or
            frame.strides[0] < frame.shape[1]*3 or not tensor.flags.c_contiguous):
        return False
    status = function(frame.ctypes.data, frame.shape[1], frame.shape[0], frame.strides[0],
                      inverse.ctypes.data, size, border,
                      crop.ctypes.data, rgb.ctypes.data, tensor.ctypes.data)
    if status:
        raise RuntimeError(function.library.hm_crop_error().decode())
    return True
