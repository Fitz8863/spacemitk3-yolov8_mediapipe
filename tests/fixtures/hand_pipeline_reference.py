"""MediaPipe Hand Landmarker models with OpenCV preprocessing and video ROIs.

SSD decode, weighted NMS and rotated ROI constants follow Google's graphs.
This is a small board adapter, not the full MediaPipe Tasks SDK.
"""
import math
import time
from pathlib import Path

import cv2
import numpy as np

from mediapi_hand.tflite_runtime import Model as TFLiteModel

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
        return self.session.run(self.output_names, {self.input_name: image[None]})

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
    def __init__(self, model_dir, backend='onnx', threads=4,
                 max_hands=2, detection_confidence=.5,
                 presence_confidence=.5, affinity='14;15', tracking=True,
                 recheck_interval=1, nms_iou=.3, association_iou=.5):
        model_dir = Path(model_dir)
        def load(name):
            if backend == 'tflite':
                return TFLiteModel(model_dir/(name+'.tflite'), threads)
            if (Path(__file__).resolve().parent/'build/libhand_ort.so').is_file():
                from mediapi_hand.ort_native import Model
                return Model(model_dir/(name+'.onnx'), threads, backend, affinity)
            return ONNXModel(model_dir/(name+'.onnx'), threads, backend, affinity)
        self.palm = load('hand_detector')
        try:
            self.landmark = load('hand_landmarks_detector')
        except Exception:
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

    def palms(self, frame):
        h,w = frame.shape[:2]
        side = max(w,h)
        tensor = crop_tensor(frame,(w/2,h/2,side,0),192)
        start = time.perf_counter()
        raw,logits = self.palm(tensor)
        infer_ms = (time.perf_counter()-start)*1000
        scores = 1 / (1+np.exp(-np.clip(logits.reshape(-1),-80,80)))
        keep = scores >= self.detection_confidence
        raw = raw.reshape(-1,18)[keep]
        scores = scores[keep]
        anchors = self.anchors[keep]
        if not len(raw):
            return [],infer_ms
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
        return result,infer_ms

    def process(self, frame):
        start = time.perf_counter()
        rois = self.rois.copy() if self.tracking else []
        palm_ms = 0.0
        palm_ran = (not rois or (len(rois) < self.max_hands and
                    self.frame_index-self.last_detection >= self.recheck_interval))
        if palm_ran:
            self.last_detection = self.frame_index
            detected,palm_ms = self.palms(frame)
            for roi in detected:
                if not rois or max(iou(roi_box(roi),np.stack([roi_box(r) for r in rois]))) <= self.association_iou:
                    rois.append(roi)
                if len(rois) >= self.max_hands:
                    break
        hands = []
        next_rois = []
        landmark_ms = 0.0
        landmark_runs = 0
        for roi in rois[:self.max_hands]:
            if roi[2] < 2 or not np.isfinite(roi).all():
                continue
            tensor = crop_tensor(frame,roi,224,cv2.BORDER_REPLICATE)
            t = time.perf_counter()
            raw,presence,handedness,world = self.landmark(tensor)
            landmark_ms += (time.perf_counter()-t)*1000
            landmark_runs += 1
            presence = float(presence.reshape(-1)[0])
            if presence < self.presence_confidence:
                continue
            co,si = math.cos(roi[3]),math.sin(roi[3])
            rotation = np.array([[co,-si],[si,co]],np.float32)
            points = raw.reshape(21,3).copy()
            points[:,:2] = (points[:,:2]/224-.5) @ rotation.T * roi[2] + roi[:2]
            points[:,2] *= roi[2]/(224*.4)
            world = world.reshape(21,3).copy()
            world[:,:2] = world[:,:2] @ rotation.T
            handedness = float(handedness.reshape(-1)[0])
            hands.append(dict(points=points,world=world,presence=presence,
                              label='Right' if handedness >= .5 else 'Left',
                              handedness_score=max(handedness,1-handedness),roi=roi))
            next_rois.append(next_roi(points))
        self.rois = next_rois
        self.frame_index += 1
        return hands,dict(pipeline_ms=(time.perf_counter()-start)*1000,
                          palm_ms=palm_ms,landmark_ms=landmark_ms,
                          palm_runs=int(palm_ran),landmark_runs=landmark_runs)

    def close(self):
        self.palm.close()
        self.landmark.close()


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
