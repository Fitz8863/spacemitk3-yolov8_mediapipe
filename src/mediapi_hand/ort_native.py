"""Use one C++ ORT runtime for CPU/SpaceMIT; avoids Python-binding ABI conflicts."""
import ctypes as C
import json
from . import PROJECT_ROOT
import numpy as np
from .ep_affinity import worker_snapshot, compare_workers


class Model:
    def __init__(self, path, threads, backend, affinity, batch_size=1):
        if isinstance(batch_size, bool) or batch_size not in (1, 2):
            raise ValueError('batch_size must be 1 or 2')
        self.batch_size=batch_size
        self.lib=C.CDLL(str(PROJECT_ROOT/'build/libhand_ort.so'))
        for name,result,args in [
            ('hm_error',C.c_char_p,[]),
            ('hm_affinity',C.c_char_p,[C.c_void_p]),
            ('hm_create',C.c_void_p,[C.c_char_p,C.c_int,C.c_int,C.c_char_p]),
            ('hm_run',C.c_int,[C.c_void_p,C.c_void_p,C.c_size_t]),
            ('hm_output',C.POINTER(C.c_float),[C.c_void_p,C.c_int,C.POINTER(C.c_size_t)]),
            ('hm_delete',None,[C.c_void_p]),
        ]:
            f=getattr(self.lib,name);f.restype=result;f.argtypes=args
        self.handle=self.lib.hm_create(str(path).encode(),threads,
                                        int(backend=='spacemit'),affinity.encode())
        if not self.handle:
            raise RuntimeError(self.lib.hm_error().decode())
        self.binding=json.loads(self.lib.hm_affinity(self.handle).decode())
        self.shapes=[(batch_size,2016,18),(batch_size,2016,1)]
        if 'landmarks' in str(path):
            self.shapes=[(batch_size,63),(batch_size,1),(batch_size,1),(batch_size,63)]
        self.version='C++ vendor ORT'
        if backend == 'spacemit':
            try:
                # Construct lazy runtime streams, then independently observe actual CPU work.
                shape=(batch_size,224,224,3) if 'landmarks' in str(path) else (batch_size,192,192,3)
                tensor=np.zeros(shape,np.float32)
                self(tensor)
                self.binding=json.loads(self.lib.hm_affinity(self.handle).decode())
                if not self.binding.get('configured'):
                    raise RuntimeError('EP绑核适配未加载，请通过 ./run.sh 启动')
                before=worker_snapshot()
                for _ in range(5):
                    self(tensor)
                verification=compare_workers(before,worker_snapshot(),self.binding['linux_cpus'])
                self.binding.update(verification)
            except Exception:
                self.close()
                raise

    def __call__(self, image):
        image=np.ascontiguousarray(image,dtype=np.float32)
        if self.lib.hm_run(self.handle,image.ctypes.data,image.size):
            raise RuntimeError(self.lib.hm_error().decode())
        outputs=[]
        for i,shape in enumerate(self.shapes):
            count=C.c_size_t()
            pointer=self.lib.hm_output(self.handle,i,C.byref(count))
            if not pointer or count.value != np.prod(shape):
                raise RuntimeError('Unexpected ORT output size')
            outputs.append(np.ctypeslib.as_array(pointer,shape=(count.value,)).reshape(shape).copy())
        return outputs

    def close(self):
        if self.handle:
            self.lib.hm_delete(self.handle)
            self.handle=None
