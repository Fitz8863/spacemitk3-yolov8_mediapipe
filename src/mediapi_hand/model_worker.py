"""Single EP caller: overlap X100 work without concurrent model Run calls."""
from concurrent.futures import ThreadPoolExecutor
import time

from .runtime_workers import bind_x100


class SerialModelWorker:
    def __init__(self):
        self.affinity = {}
        self.pending = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='hand-ep',
                                           initializer=self._initialize)

    def _initialize(self):
        self.affinity = bind_x100()

    @staticmethod
    def _run(model, tensor, submitted_at):
        started_at, cpu_started = time.perf_counter(), time.thread_time()
        outputs = model(tensor)  # Includes output copies before another Run can overwrite them.
        completed_at = time.perf_counter()
        return dict(outputs=outputs, started_at=started_at, completed_at=completed_at,
                    wall_ms=(completed_at-started_at)*1000,
                    cpu_ms=(time.thread_time()-cpu_started)*1000,
                    queue_ms=(started_at-submitted_at)*1000)

    def submit(self, model, tensor):
        if self.pending is not None:
            raise RuntimeError('EP worker permits only one outstanding model call')
        self.pending = self.executor.submit(self._run,model,tensor,time.perf_counter())

    def result(self):
        future,self.pending = self.pending,None
        return future.result()

    def drain(self):
        if self.pending is not None:
            self.result()

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
