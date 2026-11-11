import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORES = {
    'yolov8n': ('8', 1),
    'yolov8s': ('9;10', 2),
    'mediapi': ('11', 1),
}
WORKERS = tuple(CORES)
STREAM_TYPES = {'camera', 'file'}


def _config_path(path):
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    local = (Path.cwd() / candidate).resolve()
    if local.is_file():
        return local
    return (ROOT / candidate).resolve()


def _resolve_asset(value, config_path):
    """Resolve an asset relative to the config directory, then All/."""
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path.resolve()
    beside_config = (config_path.parent / path).resolve()
    if beside_config.exists():
        return beside_config
    return (ROOT / path).resolve()


def source_type(source):
    """Infer a stream type from a stream mapping or a source value."""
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
    if value.isdigit() or value.startswith('/dev/video'):
        return 'camera'
    if value.lower() in {'camera', 'cam', 'webcam'}:
        return 'camera'
    return 'file'


def _positive_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f'{label} must be positive')


def _normalize_stream(stream, index, config_path, defaults):
    if not isinstance(stream, dict):
        raise ValueError(f'streams[{index}] must be an object')
    item = copy.deepcopy(stream)
    name = item.get('name', item.get('id'))
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'streams[{index}] requires a non-empty name')
    name = name.strip()
    item['name'] = name
    raw_source = item.get('source', item.get('path', item.get('device')))
    if raw_source is None:
        raise ValueError(f'streams[{index}] requires source')
    kind = source_type(item)
    if kind == 'video':
        kind = 'file'
    if kind not in STREAM_TYPES:
        raise ValueError(f'streams[{index}] type must be camera or file/video')
    item['type'] = kind

    if kind == 'camera':
        if isinstance(raw_source, int) or str(raw_source).strip().isdigit():
            raw_source = f'/dev/video{raw_source}'
        source = str(raw_source).strip()
        if not source.startswith('/dev/video'):
            raise ValueError(f'camera stream {name} source must be /dev/videoN')
        item['source'] = source
        item['device'] = source
        item.setdefault('decoder', 'vpu')
    else:
        if isinstance(raw_source, (int, float, bool)):
            raise ValueError(f'video stream {name} source must be a file path')
        source = _resolve_asset(raw_source, config_path)
        if not source.is_file():
            raise ValueError(f'Video source missing: {source}')
        item['source'] = str(source)
        item['path'] = str(source)
        item.setdefault('loop', True)
        item.setdefault('decoder', 'auto')

    item.setdefault('width', defaults['width'])
    item.setdefault('height', defaults['height'])
    item.setdefault('fps', defaults['fps'])
    _positive_number(item['width'], f'{name}.width')
    _positive_number(item['height'], f'{name}.height')
    _positive_number(item['fps'], f'{name}.fps')
    if int(item['width']) != item['width'] or int(item['height']) != item['height']:
        raise ValueError(f'{name} dimensions must be integers')
    if int(item['width']) % 2 or int(item['height']) % 2:
        raise ValueError(f'{name} dimensions must be even')
    item['width'] = int(item['width'])
    item['height'] = int(item['height'])
    item['fps'] = float(item['fps'])
    if item['fps'].is_integer():
        item['fps'] = int(item['fps'])
    return item


def _validate_stream_routes(cfg):
    streams = cfg.get('streams')
    if not isinstance(streams, list) or len(streams) != 2:
        raise ValueError('streams must contain exactly camera and video')
    defaults = cfg.get('camera', {})
    defaults = {
        'width': defaults.get('width', 1280),
        'height': defaults.get('height', 720),
        'fps': defaults.get('fps', 30),
    }
    config_path = cfg.pop('_config_path')
    normalized = [_normalize_stream(item, i, config_path, defaults) for i, item in enumerate(streams)]
    names = [item['name'] for item in normalized]
    if len(set(names)) != len(names):
        raise ValueError('stream names must be unique')
    by_name = {item['name']: item for item in normalized}
    cameras = [item for item in normalized if item['type'] == 'camera']
    videos = [item for item in normalized if item['type'] == 'file']
    if len(cameras) != 1 or len(videos) != 1:
        raise ValueError('streams must contain exactly one camera and one video')

    routes = cfg.get('routes')
    if not isinstance(routes, dict) or set(routes) != set(WORKERS):
        raise ValueError(f'routes must map exactly {", ".join(WORKERS)}')
    for worker, target in routes.items():
        if target not in by_name:
            raise ValueError(f'{worker} route references unknown stream {target!r}')
    camera_name = cameras[0]['name']
    video_name = videos[0]['name']
    if routes['mediapi'] != camera_name:
        raise ValueError('mediapi must route to the camera stream')
    if routes['yolov8n'] != video_name or routes['yolov8s'] != video_name:
        raise ValueError('yolov8n and yolov8s must route to the video stream')

    # Keep the old alias for callers that still read cfg['camera']; streams is
    # the source of truth for the dual-input application.
    camera = copy.deepcopy(cameras[0])
    camera['device'] = camera['source']
    cfg['streams'] = normalized
    cfg['routes'] = dict(routes)
    cfg['camera'] = camera
    cfg['video'] = copy.deepcopy(videos[0])
    return cfg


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
    cfg['_config_path'] = config_path

    # Accept the pre-dual-input camera block while normalizing it to streams.
    if 'streams' not in cfg:
        camera = copy.deepcopy(cfg.get('camera', {}))
        if 'source' not in camera:
            camera['source'] = camera.get('device')
        cfg['streams'] = [
            dict(camera, name='camera', type='camera'),
            {
                'name': 'video',
                'type': 'file',
                'source': '../yolov8_test/videos/mot16-09-1080p30.mp4',
            },
        ]
    if 'routes' not in cfg:
        cfg['routes'] = {'mediapi': 'camera', 'yolov8n': 'video', 'yolov8s': 'video'}
    _validate_stream_routes(cfg)

    for name, (cores, threads) in CORES.items():
        if cfg[name]['ep_affinity'] != cores or cfg[name]['intra_threads'] != threads:
            raise ValueError(f'{name} requires EP {cores} / {threads} threads')
    if cfg['mediapi']['max_hands'] != 2:
        raise ValueError('Two-hand recognition must remain enabled')

    for stream in cfg['streams']:
        decoder = stream.get('decoder', 'auto')
        if decoder not in {'vpu', 'cpu', 'auto'}:
            raise ValueError('stream decoder must be vpu/cpu/auto')
        if stream['type'] == 'camera' and decoder == 'cpu':
            # CPU remains supported for diagnostics, but VPU is the default.
            pass
    camera = cfg['camera']
    if camera['width'] <= 0 or camera['height'] <= 0 or camera['width'] % 2 or camera['height'] % 2:
        raise ValueError('Invalid camera dimensions')
    if camera['fps'] <= 0:
        raise ValueError('Invalid camera fps')

    pipeline = cfg['pipeline']
    if pipeline['mode'] != 'latest':
        raise ValueError('Only independent latest-frame mode is supported')
    prepare_fps = pipeline.get('prepare_fps', camera['fps'])
    if not pipeline['target_fps'] <= prepare_fps <= camera['fps']:
        raise ValueError('prepare_fps must cover target_fps and not exceed camera fps')
    if not 2 <= pipeline['shared_slots'] <= 8:
        raise ValueError('shared_slots must be 2..8')
    if not 160 <= cfg['display']['preview_width'] <= 1280:
        raise ValueError('Invalid preview_width')

    for name in ['yolov8n', 'yolov8s']:
        model = _resolve_asset(cfg[name]['model'], config_path)
        if not model.is_file():
            raise ValueError(f'Model missing: {model}')
        cfg[name]['model'] = str(model)
    models = _resolve_asset(cfg['mediapi']['models'], config_path)
    if not models.is_dir():
        raise ValueError(f'MediaPipe model directory missing: {models}')
    cfg['mediapi']['models'] = str(models)
    cfg.pop('_config_path', None)
    return cfg
