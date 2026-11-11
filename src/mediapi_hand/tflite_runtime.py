"""Minimal float32 TFLite inference via the installed public C API."""
import ctypes as C
import ctypes.util
import numpy as np


class Model:
    def __init__(self, path, threads=4):
        self.interpreter = None
        self.model = None
        name = ctypes.util.find_library('tensorflow-lite')
        if not name:
            # This fallback is for development comparison on the desktop only.
            import tensorflow as tf
            self.tf = tf.lite.Interpreter(model_path=str(path), num_threads=threads)
            self.tf.allocate_tensors()
            self.inputs = self.tf.get_input_details()
            self.outputs = self.tf.get_output_details()
            return
        self.tf = None
        self.lib = C.CDLL(name)
        def bind(name, result, *args):
            fun = getattr(self.lib, name)
            fun.restype, fun.argtypes = result, list(args)
            return fun
        ptr, integer, size = C.c_void_p, C.c_int, C.c_size_t
        self.version_fn = bind('TfLiteVersion', C.c_char_p)
        self.create_model = bind('TfLiteModelCreateFromFile', ptr, C.c_char_p)
        self.delete_model = bind('TfLiteModelDelete', None, ptr)
        self.create_options = bind('TfLiteInterpreterOptionsCreate', ptr)
        self.set_threads = bind('TfLiteInterpreterOptionsSetNumThreads', None, ptr, integer)
        self.delete_options = bind('TfLiteInterpreterOptionsDelete', None, ptr)
        self.create_interpreter = bind('TfLiteInterpreterCreate', ptr, ptr, ptr)
        self.delete_interpreter = bind('TfLiteInterpreterDelete', None, ptr)
        self.allocate = bind('TfLiteInterpreterAllocateTensors', integer, ptr)
        self.invoke_fn = bind('TfLiteInterpreterInvoke', integer, ptr)
        self.input_fn = bind('TfLiteInterpreterGetInputTensor', ptr, ptr, integer)
        self.output_fn = bind('TfLiteInterpreterGetOutputTensor', ptr, ptr, integer)
        self.output_count = bind('TfLiteInterpreterGetOutputTensorCount', integer, ptr)
        self.dim_count = bind('TfLiteTensorNumDims', integer, ptr)
        self.dim_fn = bind('TfLiteTensorDim', integer, ptr, integer)
        self.type_fn = bind('TfLiteTensorType', integer, ptr)
        self.data_fn = bind('TfLiteTensorData', ptr, ptr)
        self.bytes_fn = bind('TfLiteTensorByteSize', size, ptr)
        self.model = self.create_model(str(path).encode())
        if not self.model:
            raise RuntimeError(f'Cannot load model: {path}')
        options = self.create_options()
        self.set_threads(options, threads)
        self.interpreter = self.create_interpreter(self.model, options)
        self.delete_options(options)
        if not self.interpreter or self.allocate(self.interpreter):
            raise RuntimeError(f'TFLite allocation failed: {path}')
        self.input = self._array(self.input_fn(self.interpreter, 0))
        self.output_arrays = [self._array(self.output_fn(self.interpreter, i))
                              for i in range(self.output_count(self.interpreter))]

    def _array(self, tensor):
        if self.type_fn(tensor) != 1:
            raise ValueError('Only float32 tensors are supported')
        shape = tuple(self.dim_fn(tensor, i) for i in range(self.dim_count(tensor)))
        pointer = C.cast(self.data_fn(tensor), C.POINTER(C.c_float))
        return np.ctypeslib.as_array(pointer, shape=shape)

    @property
    def version(self):
        return 'desktop TensorFlow' if self.tf else self.version_fn().decode()

    def __call__(self, image):
        if self.tf:
            self.tf.set_tensor(self.inputs[0]['index'], image.reshape(self.inputs[0]['shape']))
            self.tf.invoke()
            return [self.tf.get_tensor(d['index']) for d in self.outputs]
        np.copyto(self.input, image.reshape(self.input.shape))
        if self.invoke_fn(self.interpreter):
            raise RuntimeError('TFLite invocation failed')
        return [a.copy() for a in self.output_arrays]

    def close(self):
        if self.interpreter:
            self.input = None
            self.output_arrays = None
            self.delete_interpreter(self.interpreter)
            self.interpreter = None
        if self.model:
            self.delete_model(self.model)
            self.model = None
