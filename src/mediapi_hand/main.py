#!/usr/bin/env python3
"""K3 hand recognition from video files or V4L2 cameras, using bounded FIFOs."""
import argparse
import csv
import json
import signal
import time
from collections import deque
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import PROJECT_ROOT as ROOT
from .configuration import load_config
from .hand_pipeline import HandPipeline, draw_hands
from .input_source import InputSource
from .stream_pipeline import VideoStream, END
from .runtime_workers import bind_x100

stop_requested = False


def stop(*_):
    global stop_requested
    stop_requested = True


class Timing:
    """All-run exact mean; bounded recent samples for percentiles on live input."""
    def __init__(self):
        self.values = deque(maxlen=4096)
        self.total = 0.0
        self.count = 0

    def add(self, value):
        self.total += value
        self.count += 1
        self.values.append(value)

    def summary(self):
        if not self.count:
            return dict(mean=0, p50=0, p95=0)
        return dict(mean=self.total/self.count,
                    p50=float(np.percentile(self.values, 50)),
                    p95=float(np.percentile(self.values, 95)))


def main():
    process_start = time.perf_counter()
    parser = argparse.ArgumentParser(description='K3 手部21点识别：视频文件 / 摄像头')
    parser.add_argument('--config', default='config.json')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--input', '--video', dest='input', help='视频路径或 /dev/videoN')
    source.add_argument('--camera', help='摄像头路径或编号，例如 /dev/video1 或 1')
    parser.add_argument('--backend', choices=['spacemit', 'onnx', 'tflite'])
    parser.add_argument('--threads', '--intra-threads', type=int)
    parser.add_argument('--ep-affinity', help='A100 Linux核号，例如10;11')
    parser.add_argument('--max-hands', type=int, choices=[1, 2])
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--start-frame', type=int)
    parser.add_argument('--no-display', action='store_true')
    parser.add_argument('--no-tracking', action='store_true')
    parser.add_argument('--landmark-overlap', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--output', help='指定结果目录，同时开启结果保存')
    parser.add_argument('--loop', action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    path = Path(args.config).expanduser()
    if not path.is_absolute():
        path = ROOT/path
    overrides = {key: getattr(args, key) for key in
                 ['input', 'backend', 'threads', 'max_hands', 'max_frames', 'start_frame', 'loop', 'landmark_overlap']}
    if args.ep_affinity is not None:
        overrides['affinity'] = args.ep_affinity
    if args.input is not None:
        overrides['input_type'] = 'auto'
    if args.camera is not None:
        overrides.update(input=args.camera, input_type='camera')
    if args.no_display:
        overrides['display_enabled'] = False
    if args.no_tracking:
        overrides['tracking'] = False
    if args.output:
        overrides['save_results'] = True
    config = load_config(path, overrides)
    config['display'] = config['display_enabled']  # Preserve report compatibility.
    model_dir = (ROOT/Path(config['models']).expanduser()).resolve()
    config['models'] = str(model_dir)
    output = None
    if config['save_results']:
        output = ROOT/(args.output or str(Path(config['results_dir'])/
                       datetime.now().strftime('%Y%m%d-%H%M%S-%f')))
        output.mkdir(parents=True, exist_ok=False)
        (output/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2))
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    cv2.setNumThreads(1)
    pipeline = None
    try:
        if config['display']:
            cv2.namedWindow('K3 Hand Landmarker', cv2.WINDOW_AUTOSIZE)
        pipeline = HandPipeline(model_dir, backend=config['backend'], threads=config['threads'],
                                max_hands=config['max_hands'], affinity=config['affinity'],
                                detection_confidence=config['detection_confidence'],
                                presence_confidence=config['presence_confidence'],
                                tracking=config['tracking'], recheck_interval=config['recheck_interval'],
                                nms_iou=config['nms_iou'], association_iou=config['association_iou'],
                                cpu_optimization=config['cpu_optimization'],
                                landmark_overlap=config['landmark_overlap'],
                                landmark_batch=config['landmark_batch'])
        display_binding = bind_x100()
        ep_binding = {name: getattr(getattr(pipeline, name), 'binding', {})
                      for name in ['palm','landmark','landmark_batch']
                      if getattr(pipeline, name, None) is not None}
        print('EP_BINDING '+json.dumps(ep_binding,ensure_ascii=False),flush=True)
        config['ep_binding'] = ep_binding
        initialization_s = time.perf_counter()-process_start
        pass_index = 0
        while not stop_requested:
            target = output
            if output and pass_index:
                target = output/f'pass-{pass_index+1}'
                target.mkdir()
            pipeline.rois = []
            run_pass(pipeline, config, target, initialization_s, process_start, display_binding)
            if not config['loop']:
                break
            pass_index += 1
    finally:
        if pipeline:
            pipeline.close()
        if config['display']:
            cv2.destroyAllWindows()
    return 0


def run_pass(pipeline, config, output, initialization_s, process_start, display_binding=None):
    source = InputSource(config, ROOT)
    try:
        return consume_source(source, pipeline, config, output, initialization_s, process_start, display_binding)
    finally:
        source.close()


def consume_source(source, pipeline, config, output, initialization_s, process_start, display_binding=None):
    width, height = source.width, source.height
    expected_frames = source.frame_count
    stream = VideoStream(source, pipeline, config['start_frame'], config['max_frames'], config['queue_depth'],
                         camera_queue_policy=config['camera_queue_policy'],
                         cpu_optimization=config['cpu_optimization'])
    display = config['display']
    display_scale = min(1, config['display_width']/width)
    preview_enabled = bool(output and config['save_preview'])
    render = display or preview_enabled
    frame_count = detected_frames = hand_count = palm_runs = landmark_runs = displayed = 0
    best_presence = -1
    best_frame = snapshot = None
    last_log = time.perf_counter()
    recent = deque(maxlen=31)
    timing = {key: Timing() for key in ['decode_ms', 'pipeline_ms', 'draw_display_ms',
              'completion_interval_ms', 'latency_ms', 'palm_ms_per_inference', 'landmark_ms_per_frame',
              'preparation_ms', 'preprocess_ms', 'postprocess_ms', 'ep_wall_ms',
              'capture_to_inference_ms', 'inference_to_display_ms', 'input_queue_wait_ms', 'output_queue_wait_ms',
              'preparation_cpu_ms', 'inference_cpu_ms', 'landmark_prepare_ms',
              'landmark_prepare_cpu_ms', 'landmark_prepare_wait_ms', 'landmark_ep_ms',
              'ep_caller_cpu_ms', 'ep_queue_wait_ms', 'cpu_ep_overlap_ms']}
    fieldnames = ['frame', 'source_pts_ms', 'hands', 'decode_ms', 'pipeline_ms', 'palm_ms',
                 'landmark_ms', 'draw_display_ms', 'completion_interval_ms', 'latency_ms',
                 'palm_runs', 'landmark_runs', 'preparation_ms', 'preprocess_ms', 'postprocess_ms',
                 'ep_wall_ms', 'capture_to_inference_ms', 'inference_to_display_ms',
                 'input_queue_wait_ms', 'output_queue_wait_ms', 'preparation_cpu_ms', 'inference_cpu_ms',
                 'decoded_at', 'inference_started_at', 'inference_completed_at', 'display_submitted_at', 'landmark_prepare_ms', 'landmark_prepare_cpu_ms',
                 'landmark_prepare_wait_ms', 'landmark_ep_ms', 'ep_caller_cpu_ms',
                 'ep_queue_wait_ms', 'cpu_ep_overlap_ms']
    print(f"START input_type={source.kind} input={source.location} "
          f"size={width}x{height} negotiated_fps={source.fps:.4f} fourcc={source.fourcc} "
          f"backend={config['backend']} threads={config['threads']} display={display} "
          f"output={output or 'disabled'}", flush=True)
    if source.rejected_properties:
        print('CAMERA_PROPERTIES_NOT_APPLIED '+', '.join(source.rejected_properties), flush=True)
    if output:
        (output/'source.json').write_text(json.dumps(source.metadata(), ensure_ascii=False, indent=2))
    handle_context = (output/'frames.csv').open('w', newline='') if output else nullcontext(None)
    error = None
    completed = False
    previous_frame_index = config['start_frame']-1
    display_cpu_s = 0.0
    with handle_context as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames) if handle else None
        if writer:
            writer.writeheader()
        loop_start = time.perf_counter()
        ui_cpu_start = time.thread_time()
        previous = loop_start
        recent.append(loop_start)
        try:
            stream.start()
            while not stop_requested:
                packet = stream.read()
                if packet is END:
                    completed = True
                    break
                frame_index = packet['frame_index']
                if frame_index <= previous_frame_index:
                    raise RuntimeError('输入帧号重复或倒退')
                if not (stream.policy == 'latest') and frame_index != config['start_frame']+frame_count:
                    raise RuntimeError('FIFO 输入帧序列不连续')
                previous_frame_index = frame_index
                frame, hands, stats = packet['frame'], packet['hands'], packet['stats']
                draw_start = time.perf_counter()
                draw_cpu_start = time.thread_time()
                shown = None
                if render:
                    shown = (cv2.resize(frame, None, fx=display_scale, fy=display_scale,
                             interpolation=cv2.INTER_LINEAR) if display_scale < 1 else frame.copy())
                    if config['mirror']:
                        shown = cv2.flip(shown, 1)
                    if config['draw_landmarks']:
                        draw_hands(shown, hands, display_scale, config['mirror'])
                    if config['show_fps']:
                        fps = (len(recent)-1)/(recent[-1]-recent[0]) if len(recent) > 1 else 0
                        position = str(frame_index+1) if source.live else f'{frame_index+1}/{expected_frames}'
                        elapsed = max(time.perf_counter()-loop_start, 1e-6)
                        infer_fps = stream.inferred_count/elapsed
                        text = f'D {fps:.1f} | I {infer_fps:.1f} FPS | hands {len(hands)} | {position}'
                        cv2.rectangle(shown, (0, 0), (shown.shape[1], 38), (20, 20, 20), -1)
                        cv2.putText(shown, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                                    .65, (255, 255, 255), 2, cv2.LINE_AA)
                key = -1
                if display:
                    cv2.imshow('K3 Hand Landmarker', shown)
                    display_submitted_at = time.perf_counter()
                    key = cv2.waitKey(1) & 0xff
                    displayed += 1
                    if cv2.getWindowProperty('K3 Hand Landmarker', cv2.WND_PROP_VISIBLE) < 1:
                        stop()
                draw_ms = (time.perf_counter()-draw_start)*1000
                display_cpu_s += time.thread_time()-draw_cpu_start
                current = time.perf_counter()
                interval = (current-previous)*1000
                recent.append(current)
                previous = current
                row = dict(frame=frame_index, source_pts_ms=packet['source_pts_ms'], hands=len(hands),
                           decode_ms=packet['decode_ms'], draw_display_ms=draw_ms,
                           completion_interval_ms=interval,
                           latency_ms=((display_submitted_at if display else current)-packet['captured_at'])*1000,
                           preparation_ms=packet.get('preparation_ms', 0),
                           input_queue_wait_ms=packet['input_queue_wait_ms'],
                           output_queue_wait_ms=packet['output_queue_wait_ms'],
                           preparation_cpu_ms=packet.get('preparation_cpu_ms', 0),
                           inference_cpu_ms=packet['inference_cpu_ms'],
                           capture_to_inference_ms=(packet['inference_started_at']-packet['captured_at'])*1000,
                           inference_to_display_ms=((display_submitted_at if display else current)-packet['inference_completed_at'])*1000,
                           decoded_at=packet['captured_at'],
                           inference_started_at=packet['inference_started_at'],
                           inference_completed_at=packet['inference_completed_at'],
                           display_submitted_at=display_submitted_at if display else None, **stats)
                for key_name in ['preprocess_ms', 'postprocess_ms', 'ep_wall_ms', 'landmark_prepare_ms',
                                 'landmark_prepare_cpu_ms', 'landmark_prepare_wait_ms', 'landmark_ep_ms',
                                 'ep_caller_cpu_ms', 'ep_queue_wait_ms', 'cpu_ep_overlap_ms']:
                    row.setdefault(key_name, 0.0)
                if writer:
                    writer.writerow(row)
                for key_name in ['decode_ms', 'pipeline_ms', 'draw_display_ms', 'completion_interval_ms', 'latency_ms',
                                 'preparation_ms', 'preprocess_ms', 'postprocess_ms', 'ep_wall_ms',
                                 'capture_to_inference_ms', 'inference_to_display_ms', 'input_queue_wait_ms',
                                 'output_queue_wait_ms', 'preparation_cpu_ms', 'inference_cpu_ms',
                                 'landmark_prepare_ms', 'landmark_prepare_cpu_ms', 'landmark_prepare_wait_ms',
                                 'landmark_ep_ms', 'ep_caller_cpu_ms', 'ep_queue_wait_ms', 'cpu_ep_overlap_ms']:
                    timing[key_name].add(row[key_name])
                if stats['palm_runs']:
                    timing['palm_ms_per_inference'].add(stats['palm_ms'])
                if stats['landmark_runs']:
                    timing['landmark_ms_per_frame'].add(stats['landmark_ms'])
                frame_count += 1
                detected_frames += bool(hands)
                hand_count += len(hands)
                palm_runs += stats['palm_runs']
                landmark_runs += stats['landmark_runs']
                if preview_enabled:
                    if frame_count == 1 or frame_count % 500 == 0:
                        snapshot = shown.copy()
                    if hands:
                        confidence = max(h['presence'] for h in hands)
                        if confidence > best_presence:
                            best_presence = confidence
                            best_frame = shown.copy()
                if current-last_log >= 10:
                    suffix = '' if source.live else f'/{expected_frames}'
                    print(f'PROGRESS frames={frame_count}{suffix} fps={frame_count/(current-loop_start):.3f} '
                          f'detected_frames={detected_frames} palm_runs={palm_runs} landmark_runs={landmark_runs}', flush=True)
                    if handle:
                        handle.flush()
                    last_log = current
                if key in [ord('q'), 27]:
                    stop()
        except Exception as exc:
            error = str(exc)
        finally:
            loop_s = time.perf_counter()-loop_start
            stream.close()
    worker_status = stream.status_dict()
    dispatcher = getattr(pipeline, '_model_worker', None)
    if dispatcher is not None:
        worker_status['ep_dispatcher_affinity'] = dict(dispatcher.affinity)
    summary = dict(config=config, input_type=source.kind, input=source.location, source=source.metadata(),
                   source_width=width, source_height=height, source_fps=source.fps,
                   source_expected_frames=expected_frames, processed_frames=frame_count,
                   decoded_frames=stream.decoded_count, inferred_frames=stream.inferred_count,
                   displayed_frames=displayed, start_frame=config['start_frame'],
                   eof=bool(completed and stream.eof), interrupted=stop_requested, source_error=error,
                   sequential_decode=True, frame_skip_policy='latest' if (stream.policy == 'latest') else 'none',
                   queue_depth=1 if (stream.policy == 'latest') else config['queue_depth'],
                   captured_frames=stream.decoded_count,
                   dropped_before_inference=worker_status['drop_before_inference'],
                   dropped_before_display=worker_status['drop_before_display'],
                   capture_fps=stream.decoded_count/loop_s if loop_s else 0,
                   inference_fps=stream.inferred_count/loop_s if loop_s else 0,
                   display_fps=displayed/loop_s if loop_s else 0,
                   worker_status=worker_status,
                   ui_thread_cpu_s=time.thread_time()-ui_cpu_start,
                   draw_thread_cpu_s=display_cpu_s, display_cpu_binding=display_binding,
                   latency_basis='capture_read_completion_to_display_submit' if display else 'capture_read_completion_to_consume',
                   detected_frames=worker_status["inference_totals"]["frames_with_hands"],
                   total_hands=worker_status["inference_totals"]["total_hands"],
                   consumed_detected_frames=detected_frames, consumed_total_hands=hand_count,
                   palm_inferences=worker_status["inference_totals"]["palm_runs"],
                   landmark_inferences=worker_status["inference_totals"]["landmark_runs"],
                   inference_timing_all_packets=worker_status["inference_totals"]["stage_sum_ms"],
                   timing_distribution_scope="consumed_packets",
                   initialization_s=initialization_s, loop_s=loop_s,
                   end_to_end_fps=frame_count/loop_s if loop_s else 0,
                   total_process_s=time.perf_counter()-process_start,
                   percentile_window_frames=4096, **{key: value.summary() for key, value in timing.items()})
    if output:
        (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        if snapshot is not None:
            cv2.imwrite(str(output/'preview.jpg'), snapshot)
        if best_frame is not None:
            cv2.imwrite(str(output/'best_detection.jpg'), best_frame)
    print('SUMMARY '+json.dumps(summary, ensure_ascii=False), flush=True)
    if error:
        raise RuntimeError(error)
    return summary
