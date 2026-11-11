"""Validated JSON settings, including compatibility with existing project configs."""
import json
import math
from pathlib import Path

DEFAULTS = {
    'input': 'videos/Video_20261017173250672.avi', 'input_type': 'auto',
    'width': 1280, 'height': 720, 'fps': 30,
    'camera_fourcc': 'MJPG', 'camera_buffer_size': 1,
    'models': 'models/fp16', 'backend': 'spacemit',
    'threads': 2, 'affinity': '10;11', 'max_hands': 2,
    'detection_confidence': .5, 'presence_confidence': .5,
    'nms_iou': .3, 'association_iou': .5, 'tracking': True,
    'recheck_interval': 1, 'queue_depth': 1,
    'camera_queue_policy': 'latest', 'cpu_optimization': True, 'landmark_overlap': True,
    'landmark_batch': True,
    'display_enabled': True, 'display_width': 800,
    'mirror': False, 'draw_landmarks': True, 'show_fps': True,
    'loop': False, 'start_frame': 0, 'max_frames': 0,
    'save_results': True, 'save_preview': True, 'results_dir': 'results',
}
ALIASES = {'video': 'input', 'display': 'display_enabled',
           'intra_threads': 'threads', 'ep_affinity': 'affinity'}


def load_config(path, overrides=None):
    raw = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(raw, dict):
        raise ValueError('config.json 的顶层必须是 JSON 对象')
    for old, new in ALIASES.items():
        if old in raw:
            if new in raw and raw[new] != raw[old]:
                raise ValueError(f'配置字段 {old} 与 {new} 冲突，请只保留 {new}')
            raw[new] = raw.pop(old)
    unknown = set(raw)-set(DEFAULTS)
    if unknown:
        raise ValueError('未知配置字段：'+', '.join(sorted(unknown)))
    config = {**DEFAULTS, **raw}
    config.update({k: v for k, v in (overrides or {}).items() if v is not None})
    validate_config(config)
    return config


def validate_config(config):
    source = config['input']
    if isinstance(source, bool) or not isinstance(source, (str, int)):
        raise ValueError('input 应为视频路径、摄像头路径或非负摄像头编号')
    if (isinstance(source, str) and not source.strip()) or (isinstance(source, int) and source < 0):
        raise ValueError('input 不能为空，摄像头编号不能为负数')
    for key, values in [('input_type', ['auto', 'video', 'camera']),
                        ('backend', ['spacemit', 'onnx', 'tflite']),
                        ('camera_queue_policy', ['latest', 'fifo'])]:
        if config[key] not in values:
            raise ValueError(f'{key} 必须是 '+', '.join(values))
    for key in ['width', 'height', 'camera_buffer_size', 'threads', 'max_hands',
                'recheck_interval', 'queue_depth', 'display_width', 'start_frame', 'max_frames']:
        minimum = 0 if key in ['start_frame', 'max_frames'] else 1
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f'{key} 必须是 >= {minimum} 的整数')
    if config['max_hands'] > 2:
        raise ValueError('max_hands 当前支持 1 或 2')
    if config['threads'] > 8 or config['queue_depth'] > 8:
        raise ValueError('threads 和 queue_depth 不能超过 8')
    for key in ['fps', 'detection_confidence', 'presence_confidence', 'nms_iou', 'association_iou']:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{key} 必须是有限数值')
        if (key == 'fps' and value <= 0) or (key != 'fps' and not 0 <= value <= 1):
            raise ValueError(f'{key} 超出有效范围')
    if config['nms_iou'] >= 1:
        raise ValueError('nms_iou 必须小于 1')
    for key in ['tracking', 'display_enabled', 'mirror', 'draw_landmarks', 'show_fps',
                'loop', 'save_results', 'save_preview', 'cpu_optimization', 'landmark_overlap',
                'landmark_batch']:
        if not isinstance(config[key], bool):
            raise ValueError(f'{key} 必须是 true 或 false')
    for key in ['models', 'results_dir', 'affinity']:
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f'{key} 必须是非空字符串')
    if not isinstance(config['camera_fourcc'], str) or len(config['camera_fourcc']) not in [0, 4]:
        raise ValueError('camera_fourcc 必须为空字符串或四字符编码，例如 MJPG、YUYV')
    if config['backend'] == 'spacemit':
        try:
            cores = [int(x) for x in config['affinity'].split(';')]
        except ValueError as exc:
            raise ValueError('ep_affinity 示例：10;11') from exc
        if len(cores) != config['threads'] or len(set(cores)) != len(cores) or any(x not in range(8, 16) for x in cores):
            raise ValueError('ep_affinity 需提供与 intra_threads 数量相同、互不重复的 A100 核号（8～15）')
    is_camera = source_type(config) == 'camera'
    if is_camera and config['start_frame']:
        raise ValueError('摄像头输入不支持 start_frame')
    if is_camera and config['loop']:
        raise ValueError('摄像头是连续输入，请将 loop 设为 false')


def source_type(config):
    if config['input_type'] != 'auto':
        return config['input_type']
    value = config['input']
    return 'camera' if isinstance(value, int) or value.isdigit() or value.startswith('/dev/') else 'video'
