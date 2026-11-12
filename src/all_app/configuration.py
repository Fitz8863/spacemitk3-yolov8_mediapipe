"""Fixed EP contracts and two-camera, six-model configuration."""
import copy
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORES = {
    'yolov8n': ('8', 1),
    'yolov8s': ('9;10', 2),
    'mediapi': ('11', 1),
    'yolov8n_2': ('12', 1),
    'yolov8s_2': ('13;14', 2),
    'mediapi_2': ('15', 1),
}
WORKERS = tuple(CORES)
MODEL_TYPES = {name: name.removesuffix('_2') for name in WORKERS}
STREAM_TYPES = {'camera', 'file'}


def _config_path(path):
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    local = (Path.cwd() / candidate).resolve()
    return local if local.is_file() else (ROOT / candidate).resolve()


def _resolve_asset(value, config_path):
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path.resolve()
    beside_config = (config_path.parent / path).resolve()
    return beside_config if beside_config.exists() else (ROOT / path).resolve()


def source_type(source):
    if isinstance(source, dict):
        explicit = source.get('type', source.get('source_type'))
        if explicit:
            return str(explicit).lower()
        source = source.get('source', source.get('path', source.get('device')))
    if isinstance(source, bool):
        raise ValueError('stream source must be a path or device, not bool')
    if isinstance(source, int):
        return 'camera'
    value = str(source).strip()
    return 'camera' if value.isdigit() or value.startswith(('/dev/video', '/dev/v4l/')) else 'file'


def _positive_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{label} must be positive and finite')


def _normalize_stream(stream, index, config_path, defaults):
    if not isinstance(stream, dict):
        raise ValueError(f'streams[{index}] must be an object')
    item = copy.deepcopy(stream)
    name = item.get('name', item.get('id'))
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'streams[{index}] requires a non-empty name')
    item['name'] = name.strip()
    raw_source = item.get('source', item.get('path', item.get('device')))
    if raw_source is None:
        raise ValueError(f'streams[{index}] requires source')
    kind = source_type(item)
    kind = 'file' if kind == 'video' else kind
    if kind not in STREAM_TYPES:
        raise ValueError(f'streams[{index}] type must be camera or file/video')
    item['type'] = kind
    if kind == 'camera':
        if isinstance(raw_source, int) or str(raw_source).strip().isdigit():
            raw_source = f'/dev/video{raw_source}'
        source = str(raw_source).strip()
        if not source.startswith(('/dev/video', '/dev/v4l/')):
            raise ValueError(f'camera stream {name} source must be a V4L2 device path')
        item['source'] = item['device'] = source
        item.setdefault('decoder', 'vpu')
    else:
        if isinstance(raw_source, (int, float, bool)):
            raise ValueError(f'video stream {name} source must be a file path')
        source = _resolve_asset(raw_source, config_path)
        if not source.is_file():
            raise ValueError(f'Video source missing: {source}')
        item['source'] = item['path'] = str(source)
        item.setdefault('loop', True)
        item.setdefault('decoder', 'auto')
    for key in ('width', 'height', 'fps'):
        item.setdefault(key, defaults[key])
        _positive_number(item[key], f'{name}.{key}')
    for key in ('width', 'height'):
        if int(item[key]) != item[key] or int(item[key]) % 2:
            raise ValueError(f'{name} dimensions must be even integers')
        item[key] = int(item[key])
    if int(item['fps']) != item['fps']:
        raise ValueError(f'{name}.fps must be an integer for the camera bridge')
    item['fps'] = int(item['fps'])
    if item['decoder'] not in {'vpu', 'cpu', 'auto'}:
        raise ValueError('stream decoder must be vpu/cpu/auto')
    return item


def _validate_stream_routes(cfg, config_path):
    streams = cfg.get('streams')
    if not isinstance(streams, list) or len(streams) != 2:
        raise ValueError('streams must contain exactly two cameras')
    defaults = {'width': 1280, 'height': 720, 'fps': 30}
    normalized = [_normalize_stream(item, i, config_path, defaults) for i, item in enumerate(streams)]
    names = [item['name'] for item in normalized]
    if len(set(names)) != len(names):
        raise ValueError('stream names must be unique')
    if any(item['type'] != 'camera' for item in normalized):
        raise ValueError('six-model mode requires two camera streams')
    devices = [Path(item['source']).resolve() for item in normalized]
    if len(set(devices)) != len(devices):
        raise ValueError('camera streams must use distinct devices')
    routes = cfg.get('routes')
    if not isinstance(routes, dict) or set(routes) != set(WORKERS):
        raise ValueError(f'routes must map exactly {", ".join(WORKERS)}')
    expected = {name: names[1 if name.endswith('_2') else 0] for name in WORKERS}
    if routes != expected:
        raise ValueError('each camera must route its own YOLOv8n, YOLOv8s and MediaPipe group')
    cfg['streams'] = normalized
    cfg['routes'] = dict(routes)
    cfg['camera'] = copy.deepcopy(normalized[0])
    cfg['camera2'] = copy.deepcopy(normalized[1])


def stream_for(cfg, worker):
    if worker not in WORKERS:
        raise KeyError(worker)
    target = cfg['routes'][worker]
    for stream in cfg['streams']:
        if stream['name'] == target:
            return stream
    raise ValueError(f'route target missing: {target}')


def load(path):
    config_path = _config_path(path)
    cfg = json.loads(config_path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError('configuration root must be an object')
    _validate_stream_routes(cfg, config_path)
    for name, (cores, threads) in CORES.items():
        model_cfg = cfg.get(name)
        if not isinstance(model_cfg, dict):
            raise ValueError(f'missing model configuration: {name}')
        if model_cfg.get('ep_affinity') != cores or type(model_cfg.get('intra_threads')) is not int or model_cfg['intra_threads'] != threads:
            raise ValueError(f'{name} requires EP {cores} / {threads} threads')
        if MODEL_TYPES[name] == 'mediapi':
            if model_cfg.get('max_hands') != 2:
                raise ValueError(f'{name}: two-hand recognition must remain enabled')
            models = _resolve_asset(model_cfg['models'], config_path)
            if not models.is_dir():
                raise ValueError(f'MediaPipe model directory missing: {models}')
            model_cfg['models'] = str(models)
        else:
            model = _resolve_asset(model_cfg['model'], config_path)
            if not model.is_file():
                raise ValueError(f'Model missing: {model}')
            model_cfg['model'] = str(model)
    pipeline = cfg['pipeline']
    if not isinstance(pipeline.get('hugepages',False),bool):
        raise ValueError('hugepages must be true or false')
    if pipeline['mode'] != 'latest':
        raise ValueError('Only independent latest-frame mode is supported')
    _positive_number(pipeline['target_fps'], 'target_fps')
    prepare_fps = pipeline.get('prepare_fps', min(stream['fps'] for stream in cfg['streams']))
    _positive_number(prepare_fps, 'prepare_fps')
    if not all(pipeline['target_fps'] <= prepare_fps <= stream['fps'] for stream in cfg['streams']):
        raise ValueError('prepare_fps must cover target_fps and not exceed either source fps')
    if type(pipeline['shared_slots']) is not int or not 2 <= pipeline['shared_slots'] <= 8:
        raise ValueError('shared_slots must be 2..8')
    if not 160 <= cfg['display']['preview_width'] <= 1280:
        raise ValueError('Invalid preview_width')
    if set(cfg['display']['positions']) != set(WORKERS):
        raise ValueError('display positions must cover all six model workers')
    return cfg
