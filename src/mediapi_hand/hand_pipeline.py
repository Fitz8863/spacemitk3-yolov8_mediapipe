"""MediaPipe Hand Landmarker models with OpenCV preprocessing and video ROIs.

SSD decode, weighted NMS and rotated ROI constants follow Google's graphs.
This is a small board adapter, not the full MediaPipe Tasks SDK.
"""
import math
import time
import threading
from pathlib import Path
from . import PROJECT_ROOT

import cv2
import numpy as np

from .tflite_runtime import Model as TFLiteModel
from .model_worker import SerialModelWorker
from .native_preprocess import crop_function, sample_native

CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
               (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
               (15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
PARTIAL = [0,1,2,3,5,6,9,10,13,14,17,18]


class ONNXModel:
    def __init__(self, path, threads, backend, affinity):
        import onnxruntime as ort
        if backend == 'spacemit':
            import spacemit_ort  # Registers the vendor provider in ORT.
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        providers = ['CPUExecutionProvider']
        if backend == 'spacemit':
            providers.insert(0, ('SpaceMITExecutionProvider', {
                'SPACEMIT_EP_INTRA_THREAD_NUM': str(threads),
                'SPACEMIT_EP_INTRA_THREAD_AFFINITY': affinity,
            }))
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                           providers=providers)
        if backend == 'spacemit' and 'SpaceMITExecutionProvider' not in self.session.get_providers():
            raise RuntimeError('SpaceMIT provider did not activate')
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = ['Identity', 'Identity_1']
        if 'landmarks' in str(path):
            self.output_names += ['Identity_2', 'Identity_3']
        self.version = ort.__version__

    def __call__(self, image):
        tensor = image[None] if image.ndim == 3 else image
        return self.session.run(self.output_names, {self.input_name: tensor})

    def close(self):
        self.session = None


def normalize_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def crop_tensor(frame, roi, size, border=cv2.BORDER_CONSTANT):
    """Sample a square rotated ROI into RGB float32 [0,1], no full-frame resize."""
    cx, cy, side, rotation = roi
    co, si = math.cos(rotation), math.sin(rotation)
    scale = side / size
    inverse = np.array([[co*scale, -si*scale, cx-(co-si)*side/2],
                        [si*scale, co*scale, cy-(si+co)*side/2]], np.float32)
    crop = cv2.warpAffine(frame, inverse, (size,size),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=border)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) * np.float32(1/255)



class CropBuffer:
    """A single-owner warp/RGB/float32 scratch set; callers own its lifetime."""
    def __init__(self, size):
        self.size = size
        self.inverse = np.empty((2, 3), dtype=np.float32)
        self.crop = np.empty((size, size, 3), dtype=np.uint8)
        self.rgb = np.empty_like(self.crop)
        self.tensor = np.empty((size, size, 3), dtype=np.float32)
        self.native_crop = crop_function()

    def sample(self, frame, roi, border=cv2.BORDER_CONSTANT):
        cx, cy, side, rotation = roi
        co, si = math.cos(rotation), math.sin(rotation)
        scale = side / self.size
        self.inverse[0] = (co*scale, -si*scale, cx-(co-si)*side/2)
        self.inverse[1] = (si*scale, co*scale, cy-(si+co)*side/2)
        if self.native_crop is not None and sample_native(
                self.native_crop, frame, self.inverse, self.size, border,
                self.crop, self.rgb, self.tensor):
            return self.tensor
        cv2.warpAffine(frame, self.inverse, (self.size, self.size), dst=self.crop,
                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=border)
        cv2.cvtColor(self.crop, cv2.COLOR_BGR2RGB, dst=self.rgb)
        # Explicit float32 conversion and multiplication retain the original rounding.
        np.multiply(self.rgb, np.float32(1/255), out=self.tensor, dtype=np.float32)
        return self.tensor


class PreparedPalm:
    """An owned tensor lease; it must be released after synchronous inference."""
    def __init__(self, pool, scratch, frame_shape, preparation_ms, cpu_ms):
        self._pool = pool
        self._scratch = scratch
        self._released = False
        self.frame_shape = frame_shape
        self.preparation_ms = preparation_ms
        self.cpu_ms = cpu_ms

    @property
    def tensor(self):
        if self._released:
            raise RuntimeError('Prepared palm tensor was already released')
        return self._scratch.tensor

    def release(self):
        self._pool.release(self)


class PalmBufferPool:
    """At most 10 leases: 8 legal FIFO slots + 1 infer + 1 prepare in progress."""
    def __init__(self, capacity=10):
        self.capacity = capacity
        self.created = 0
        self._available = []
        self._lock = threading.Lock()

    def acquire(self):
        with self._lock:
            if self._available:
                return self._available.pop()
            if self.created >= self.capacity:
                raise RuntimeError('Prepared palm buffers exhausted; check packet lease ownership')
            self.created += 1
        try:
            return CropBuffer(192)
        except BaseException:
            with self._lock:
                self.created -= 1
            raise

    def release(self, lease):
        if lease._pool is not self:
            raise ValueError('Palm tensor belongs to another pool')
        with self._lock:
            if not lease._released:
                lease._released = True
                self._available.append(lease._scratch)

    def return_failed(self, scratch):
        with self._lock:
            self._available.append(scratch)

def make_anchors():
    # Fixed-size anchors: 24x24x2 + 12x12x6 = 2016.
    return np.array([((x+.5)/grid, (y+.5)/grid)
                     for grid,repeats in [(24,2),(12,6)]
                     for y in range(grid) for x in range(grid)
                     for _ in range(repeats)], np.float32)


def iou(box, boxes):
    low = np.maximum(box[:2], boxes[:,:2])
    high = np.minimum(box[2:], boxes[:,2:])
    overlap = np.prod(np.maximum(0, high-low), axis=1)
    area_a = np.prod(np.maximum(0, box[2:]-box[:2]))
    area_b = np.prod(np.maximum(0, boxes[:,2:]-boxes[:,:2]), axis=1)
    return overlap / np.maximum(area_a+area_b-overlap, 1e-9)


def roi_box(roi):
    cx,cy,side,_ = roi
    return np.array([cx-side/2,cy-side/2,cx+side/2,cy+side/2])


def next_roi(points):
    """MediaPipe HandLandmarksToRect + square_long scale=2, shift_y=-.1."""
    wrist = points[0,:2]
    finger = (points[5,:2] + points[13,:2])*.25 + points[9,:2]*.5
    vector = finger - wrist
    angle = normalize_angle(math.pi/2 - math.atan2(-vector[1],vector[0]))
    co,si = math.cos(angle),math.sin(angle)
    rotation = np.array([[co,-si],[si,co]], np.float32)
    partial = points[PARTIAL,:2]
    origin = (partial.min(axis=0)+partial.max(axis=0))*.5
    rotated = (partial-origin) @ rotation
    low,high = rotated.min(axis=0),rotated.max(axis=0)
    center = ((low+high)*.5) @ rotation.T + origin
    width,height = high-low
    center += np.array([height*.1*si,-height*.1*co])
    return (float(center[0]),float(center[1]),float(max(width,height)*2),angle)


class HandPipeline:
    def __init__(self, model_dir, backend='onnx', threads=2,
                 max_hands=2, detection_confidence=.5,
                 presence_confidence=.5, affinity='14;15', tracking=True,
                 recheck_interval=1, nms_iou=.3, association_iou=.5, cpu_optimization=False,
                 landmark_overlap=False, landmark_batch=False):
        model_dir = Path(model_dir)
        def load(name, batch_size=1):
            if backend == 'tflite':
                return TFLiteModel(model_dir/(name+'.tflite'), threads)
            if (PROJECT_ROOT/'build/libhand_ort.so').is_file():
                from .ort_native import Model
                if batch_size != 1:
                    return Model(model_dir/(name+'.onnx'), threads, backend, affinity,
                                 batch_size=batch_size)
                return Model(model_dir/(name+'.onnx'), threads, backend, affinity)
            if backend == 'spacemit':
                raise RuntimeError('EP绑核需要C++桥接库，请先执行 ./build.sh，再执行 ./run.sh')
            return ONNXModel(model_dir/(name+'.onnx'), threads, backend, affinity)
        self.palm = load('hand_detector')
        self.landmark = self.landmark_batch = None
        try:
            self.landmark = load('hand_landmarks_detector')
            if landmark_batch and landmark_overlap and max_hands == 2 and backend != 'tflite':
                self.landmark_batch = load('hand_landmarks_detector_batch2', batch_size=2)
        except Exception:
            if self.landmark is not None:
                self.landmark.close()
            self.palm.close()
            raise
        self.backend = backend
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.presence_confidence = presence_confidence
        self.tracking = tracking
        self.rois = []
        self.recheck_interval = max(1, int(recheck_interval))
        self.nms_iou = nms_iou
        self.association_iou = association_iou
        self.frame_index = 0
        self.last_detection = -self.recheck_interval
        self.anchors = make_anchors()
        self.cpu_optimization = cpu_optimization
        self._palm_buffers = PalmBufferPool()
        self._landmark_scratch = CropBuffer(224) if cpu_optimization and not landmark_overlap else None
        self.landmark_overlap = bool(landmark_overlap)
        self._model_worker = SerialModelWorker() if landmark_overlap else None
        self._landmark_buffers = [CropBuffer(224) for _ in range(max_hands)] if landmark_overlap else []
        self._batch_tensor = None
        if self.landmark_batch is not None:
            self._batch_tensor = np.empty((2,224,224,3), np.float32)
            # Each crop writes directly into its own contiguous batch slice.
            # process() drains EP before these buffers can be reused next frame.
            for index, scratch in enumerate(self._landmark_buffers):
                scratch.tensor = self._batch_tensor[index]
        self._closed = False

    def prepare_palm(self, frame):
        """Independent work suitable for an X100 producer; no tracking state read."""
        start, cpu_start = time.perf_counter(), time.thread_time()
        scratch = self._palm_buffers.acquire()
        try:
            h, w = frame.shape[:2]
            scratch.sample(frame, (w/2, h/2, max(w, h), 0))
            return PreparedPalm(self._palm_buffers, scratch, frame.shape,
                                (time.perf_counter()-start)*1000,
                                (time.thread_time()-cpu_start)*1000)
        except BaseException:
            self._palm_buffers.return_failed(scratch)
            raise

    def release_prepared(self, prepared):
        if prepared is not None:
            prepared.release()

    def _palm_tensor(self, frame, prepared_palm=None, metrics=None):
        h,w = frame.shape[:2]
        side = max(w,h)
        crop_start = time.perf_counter()
        if prepared_palm is not None:
            if prepared_palm.frame_shape != frame.shape:
                raise ValueError('Prepared palm image shape differs from input frame')
            tensor = prepared_palm.tensor
            preparation_ms = prepared_palm.preparation_ms
        else:
            tensor = crop_tensor(frame,(w/2,h/2,side,0),192)
            preparation_ms = (time.perf_counter()-crop_start)*1000
        if metrics is not None:
            metrics['preprocess_ms'] += preparation_ms
        return tensor

    def _decode_palms(self, frame, outputs, metrics=None):
        h,w = frame.shape[:2]
        side = max(w,h)
        raw,logits = outputs
        post_start = time.perf_counter()
        scores = 1 / (1+np.exp(-np.clip(logits.reshape(-1),-80,80)))
        keep = scores >= self.detection_confidence
        raw = raw.reshape(-1,18)[keep]
        scores = scores[keep]
        anchors = self.anchors[keep]
        if not len(raw):
            if metrics is not None:
                metrics['postprocess_ms'] += (time.perf_counter()-post_start)*1000
            return []
        centers = (raw[:,:2]/192+anchors)*side
        centers += np.array([(w-side)/2,(h-side)/2])
        wh = raw[:,2:4] * (side/192)
        boxes = np.concatenate([centers-wh*.5,centers+wh*.5],axis=1)
        keypoints = (raw[:,4:].reshape(-1,7,2)/192+anchors[:,None,:])*side
        keypoints += np.array([(w-side)/2,(h-side)/2])
        decoded = np.concatenate([boxes,keypoints.reshape(-1,14)],axis=1)
        order = np.argsort(-scores)
        result = []
        while len(order) and len(result) < self.max_hands:
            overlaps = iou(boxes[order[0]],boxes[order]) > self.nms_iou
            overlaps[0] = True  # Always consume the seed, including degenerate boxes.
            group = order[overlaps]
            merged = np.average(decoded[group],axis=0,weights=scores[group])
            box,kp = merged[:4],merged[4:].reshape(7,2)
            width,height = box[2:]-box[:2]
            center = (box[:2]+box[2:])*.5
            delta = kp[2]-kp[0]
            angle = normalize_angle(math.pi/2-math.atan2(-delta[1],delta[0]))
            center += np.array([height*.5*math.sin(angle),-height*.5*math.cos(angle)])
            result.append((float(center[0]),float(center[1]),float(max(width,height)*2.6),angle))
            order = order[~overlaps]
        if metrics is not None:
            metrics['postprocess_ms'] += (time.perf_counter()-post_start)*1000
        return result

    def palms(self, frame, prepared_palm=None, metrics=None):
        tensor = self._palm_tensor(frame, prepared_palm, metrics)
        start = time.perf_counter()
        outputs = self.palm(tensor)
        infer_ms = (time.perf_counter()-start)*1000
        return self._decode_palms(frame, outputs, metrics),infer_ms

    def process(self, frame, prepared_palm=None):
        if not self.landmark_overlap:
            return self._process_serial(frame, prepared_palm)
        try:
            return self._process_overlapped(frame, prepared_palm)
        finally:
            # Never release an input lease or overwrite scratch while EP is reading it.
            self._model_worker.drain()

    def _process_serial(self, frame, prepared_palm=None):
        start = time.perf_counter()
        metrics = dict(preprocess_ms=0.0, postprocess_ms=0.0)
        rois = self.rois.copy() if self.tracking else []
        palm_ms = 0.0
        palm_ran = (not rois or (len(rois) < self.max_hands and
                    self.frame_index-self.last_detection >= self.recheck_interval))
        if palm_ran:
            self.last_detection = self.frame_index
            detected,palm_ms = self.palms(frame, prepared_palm, metrics)
            association_start = time.perf_counter()
            for roi in detected:
                if not rois or max(iou(roi_box(roi),np.stack([roi_box(r) for r in rois]))) <= self.association_iou:
                    rois.append(roi)
                if len(rois) >= self.max_hands:
                    break
            metrics['postprocess_ms'] += (time.perf_counter()-association_start)*1000
        hands = []
        next_rois = []
        landmark_ms = 0.0
        landmark_runs = 0
        for roi in rois[:self.max_hands]:
            if roi[2] < 2 or not np.isfinite(roi).all():
                continue
            crop_start = time.perf_counter()
            tensor = (self._landmark_scratch.sample(frame,roi,cv2.BORDER_REPLICATE)
                      if self.cpu_optimization else crop_tensor(frame,roi,224,cv2.BORDER_REPLICATE))
            metrics['preprocess_ms'] += (time.perf_counter()-crop_start)*1000
            t = time.perf_counter()
            raw,presence,handedness,world = self.landmark(tensor)
            landmark_ms += (time.perf_counter()-t)*1000
            landmark_runs += 1
            result = self._landmark_result(roi, (raw,presence,handedness,world), metrics)
            if result is not None:
                hands.append(result[0]);next_rois.append(result[1])
        self.rois = next_rois
        self.frame_index += 1
        return hands,dict(pipeline_ms=(time.perf_counter()-start)*1000,
                          palm_ms=palm_ms,landmark_ms=landmark_ms,
                          palm_runs=int(palm_ran),landmark_runs=landmark_runs,
                          ep_wall_ms=palm_ms+landmark_ms, **metrics)

    def _landmark_result(self, roi, outputs, metrics):
        raw,presence,handedness,world = outputs
        post_start = time.perf_counter()
        presence = float(presence.reshape(-1)[0])
        if presence < self.presence_confidence:
            metrics['postprocess_ms'] += (time.perf_counter()-post_start)*1000
            return None
        co,si = math.cos(roi[3]),math.sin(roi[3])
        rotation = np.array([[co,-si],[si,co]],np.float32)
        points = raw.reshape(21,3).copy()
        points[:,:2] = (points[:,:2]/224-.5) @ rotation.T * roi[2] + roi[:2]
        points[:,2] *= roi[2]/(224*.4)
        world = world.reshape(21,3).copy()
        world[:,:2] = world[:,:2] @ rotation.T
        handedness = float(handedness.reshape(-1)[0])
        hand = dict(points=points,world=world,presence=presence,
                    label='Right' if handedness >= .5 else 'Left',
                    handedness_score=max(handedness,1-handedness),roi=roi)
        updated_roi = next_roi(points)
        metrics['postprocess_ms'] += (time.perf_counter()-post_start)*1000
        return hand,updated_roi

    def _process_overlapped(self, frame, prepared_palm=None):
        start = time.perf_counter()
        metrics = dict(preprocess_ms=0.0, postprocess_ms=0.0,
                       landmark_prepare_ms=0.0, landmark_prepare_cpu_ms=0.0,
                       landmark_prepare_wait_ms=0.0, ep_caller_cpu_ms=0.0,
                       ep_queue_wait_ms=0.0, cpu_ep_overlap_ms=0.0)
        worker = self._model_worker
        rois = self.rois.copy() if self.tracking else []
        prepared = {}
        cpu_spans = []
        ep_spans = []

        def prepare(index, roi):
            if index in prepared or roi[2] < 2 or not np.isfinite(roi).all():
                return
            before, cpu_before = time.perf_counter(), time.thread_time()
            # Each ROI has its own scratch set until its model call is complete.
            tensor = self._landmark_buffers[index].sample(frame,roi,cv2.BORDER_REPLICATE)
            done = time.perf_counter()
            metrics['landmark_prepare_ms'] += (done-before)*1000
            metrics['landmark_prepare_cpu_ms'] += (time.thread_time()-cpu_before)*1000
            metrics['preprocess_ms'] += (done-before)*1000
            cpu_spans.append((before, done))
            prepared[index] = tensor

        def complete():
            result = worker.result()
            ep_spans.append((result['started_at'], result['completed_at']))
            metrics['ep_caller_cpu_ms'] += result['cpu_ms']
            metrics['ep_queue_wait_ms'] += result['queue_ms']
            return result['outputs'], result['wall_ms']

        palm_ran = (not rois or (len(rois) < self.max_hands and
                    self.frame_index-self.last_detection >= self.recheck_interval))
        palm_ms = 0.0
        if palm_ran:
            self.last_detection = self.frame_index
            tensor = self._palm_tensor(frame, prepared_palm, metrics)
            worker.submit(self.palm, tensor)
            # Tracked ROIs cannot be changed by palm association; new ones only append.
            for index,roi in enumerate(rois[:self.max_hands]):
                prepare(index,roi)
            outputs,palm_ms = complete()
            detected = self._decode_palms(frame, outputs, metrics)
            association_start = time.perf_counter()
            for roi in detected:
                if not rois or max(iou(roi_box(roi),np.stack([roi_box(r) for r in rois]))) <= self.association_iou:
                    rois.append(roi)
                if len(rois) >= self.max_hands:
                    break
            metrics['postprocess_ms'] += (time.perf_counter()-association_start)*1000

        selected = [(i,r) for i,r in enumerate(rois[:self.max_hands])
                    if r[2] >= 2 and np.isfinite(r).all()]
        hands,next_rois = [],[]
        landmark_ms = 0.0
        if len(selected) == 2 and self.landmark_batch is not None:
            wait = time.perf_counter()
            for index,roi in selected:
                prepare(index,roi)
            metrics['landmark_prepare_wait_ms'] += (time.perf_counter()-wait)*1000
            worker.submit(self.landmark_batch, self._batch_tensor)
            outputs,landmark_ms = complete()
            for batch_index,(_,roi) in enumerate(selected):
                before = time.perf_counter()
                result = self._landmark_result(
                    roi, [value[batch_index:batch_index+1] for value in outputs], metrics)
                cpu_spans.append((before, time.perf_counter()))
                if result is not None:
                    hands.append(result[0]);next_rois.append(result[1])
        elif selected:
            index,roi = selected[0]
            wait = time.perf_counter()
            prepare(index,roi)
            metrics['landmark_prepare_wait_ms'] += (time.perf_counter()-wait)*1000
            worker.submit(self.landmark, prepared[index])
            for position,(index,roi) in enumerate(selected):
                following = selected[position+1] if position+1 < len(selected) else None
                if following is not None:
                    prepare(*following)  # CPU crop of ROI1 overlaps EP inference of ROI0.
                outputs,elapsed = complete()
                landmark_ms += elapsed
                if following is not None:
                    worker.submit(self.landmark, prepared[following[0]])
                before = time.perf_counter()
                result = self._landmark_result(roi, outputs, metrics)
                cpu_spans.append((before, time.perf_counter()))
                if result is not None:
                    hands.append(result[0]);next_rois.append(result[1])
        # Measured interval intersections, not a sum that double-counts overlapped work.
        metrics['cpu_ep_overlap_ms'] = sum(max(0.0,min(b,d)-max(a,c))*1000
                                          for a,b in cpu_spans for c,d in ep_spans)
        metrics['landmark_ep_ms'] = landmark_ms
        self.rois = next_rois
        self.frame_index += 1
        return hands,dict(pipeline_ms=(time.perf_counter()-start)*1000,
                          palm_ms=palm_ms, landmark_ms=landmark_ms,
                          palm_runs=int(palm_ran), landmark_runs=len(selected),
                          ep_wall_ms=palm_ms+landmark_ms, **metrics)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._model_worker is not None:
            self._model_worker.close()
        self.palm.close()
        self.landmark.close()
        if self.landmark_batch is not None:
            self.landmark_batch.close()


def draw_hands(frame, hands, coordinate_scale=1.0, mirror=False):
    for hand in hands:
        points = np.rint(hand['points'][:,:2]*coordinate_scale).astype(int)
        if mirror:
            points[:,0] = frame.shape[1]-1-points[:,0]
        for a,b in CONNECTIONS:
            cv2.line(frame,tuple(points[a]),tuple(points[b]),(0,220,255),2,cv2.LINE_AA)
        for i,p in enumerate(points):
            cv2.circle(frame,tuple(p),4,(30,30,255) if i in [4,8,12,16,20] else (40,240,40),-1)
        x,y = points.min(axis=0)
        cv2.putText(frame,f"{hand['label']} {hand['presence']:.2f}",
                    (max(0,int(x)),max(30,int(y)-10)),cv2.FONT_HERSHEY_SIMPLEX,.8,(20,240,20),2)
    return frame
