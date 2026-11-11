import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CORES={'yolov8n':('8',1),'yolov8s':('9;10',2),'mediapi':('11',1)}
def load(path):
    path=Path(path).expanduser()
    if not path.is_absolute():path=ROOT/path
    cfg=json.loads(path.read_text())
    for name,(cores,threads) in CORES.items():
        if cfg[name]['ep_affinity']!=cores or cfg[name]['intra_threads']!=threads:
            raise ValueError(f'{name} requires EP {cores} / {threads} threads')
    if cfg['mediapi']['max_hands']!=2:raise ValueError('Two-hand recognition must remain enabled')
    cam=cfg['camera']
    if cam['decoder'] not in ['vpu','cpu','auto']:raise ValueError('decoder must be vpu/cpu/auto')
    if cam['width']<=0 or cam['height']<=0 or cam['width']%2 or cam['height']%2 or cam['fps']<=0:raise ValueError('Invalid camera dimensions/fps')
    if cfg['pipeline']['mode']!='latest':raise ValueError('Only independent latest-frame mode is supported')
    if not cfg['pipeline']['target_fps']<=cfg['pipeline'].get('prepare_fps',cam['fps'])<=cam['fps']:raise ValueError('prepare_fps must cover target_fps and not exceed camera fps')
    if not 2<=cfg['pipeline']['shared_slots']<=8:raise ValueError('shared_slots must be 2..8')
    if not 160<=cfg['display']['preview_width']<=1280:raise ValueError('Invalid preview_width')
    for name in ['yolov8n','yolov8s']:
        model=(ROOT/cfg[name]['model']).resolve()
        if not model.is_file():raise ValueError(f'Model missing: {model}')
        cfg[name]['model']=str(model)
    cfg['mediapi']['models']=str((ROOT/cfg['mediapi']['models']).resolve())
    return cfg
