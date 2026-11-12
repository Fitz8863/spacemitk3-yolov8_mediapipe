import argparse,csv,datetime,json,multiprocessing as mp,os,queue,re,signal,time
from pathlib import Path
from .configuration import ROOT,load,WORKERS,MODEL_TYPES
from .shared import SharedFrames
from .workers import capture_source,model_worker
from .acceptance import ep_activity


def stream_config(cfg, stream_name):
    streams=cfg['streams']
    if isinstance(streams, dict):
        return streams[stream_name]
    for stream in streams:
        if stream.get('name') == stream_name:
            return stream
    raise KeyError(f'Unknown stream: {stream_name}')


def snapshot(pid):
    result={}
    for task in (Path('/proc')/str(pid)/'task').iterdir():
        try:
            raw=(task/'stat').read_text().rsplit(')',1)[1].split();status=(task/'status').read_text()
            allowed=re.search(r'^Cpus_allowed_list:\s*(.+)$',status,re.M).group(1)
            result[task.name]={'allowed':allowed,'ticks':int(raw[11])+int(raw[12]),'cpu':int(raw[36]),'starttime':int(raw[19])}
        except FileNotFoundError:pass
    return result


def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError,ValueError):
        return default


def summary(out,cfg,begin,end,before,after,pids):
    model_names=WORKERS
    result={'started_monotonic':begin,'ended_monotonic':end,'seconds':end-begin,
            'display_enabled':cfg['display']['enabled'],'single_camera':sum(stream['type']=='camera' for stream in cfg['streams'])==1,
            'mode':'independent latest frame','routes':dict(cfg['routes']),'pids':pids,
            'results':{},'streams':{}}
    for name in model_names:
        time_key='display_submitted_at' if cfg['display']['enabled'] else 'completed_at'
        with (out/(name+'.csv')).open() as f:
            rows=[r for r in csv.DictReader(f) if r.get(time_key) and begin<=float(r[time_key])<end]
        expected=sorted(int(x) for x in cfg[name]['ep_affinity'].split(';'))
        binding=ep_activity(before[name],after[name],expected)
        dist={str(i):sum(int(r['objects'])==i for r in rows) for i in range(3)} if MODEL_TYPES[name]=='mediapi' else None
        infer_path=out/(name+'.inference.csv')
        with infer_path.open() as f:
            infer_rows=[r for r in csv.DictReader(f) if r.get('inference_completed_at') and begin<=float(r['inference_completed_at'])<end]
        if rows:
            sequences=[int(row['sequence']) for row in rows]
            if any(b<=a for a,b in zip(sequences,sequences[1:])):
                raise RuntimeError(f'{name} frame sequence failed')
        result['results'][name]={
            'source':cfg['routes'][name],
            'model_type':MODEL_TYPES[name],
            'sequence_strictly_increasing':True,
            'inferred_frames':len(infer_rows),
            'inference_fps':len(infer_rows)/(end-begin),
            'frames':len(rows),'fps':len(rows)/(end-begin),
            'requested_ep_cpus':expected,**binding,
            'mean_infer_ms':sum(float(r['infer_ms']) for r in rows)/max(1,len(rows)),
            'mean_draw_ms':sum(float(r['draw_ms']) for r in rows)/max(1,len(rows)),
            'mean_latency_ms':sum(float(r['latency_ms']) for r in rows)/max(1,len(rows)),
            'first_sequence':int(rows[0]['sequence']) if rows else None,
            'last_sequence':int(rows[-1]['sequence']) if rows else None,
            'hand_distribution':dist}
    for stream in cfg['streams']:
        stream_name=stream['name']
        capture_path=out/f'{stream_name}.capture.csv'
        capture_rows=[]
        if capture_path.exists():
            with capture_path.open() as f:
                capture_rows=[r for r in csv.DictReader(f) if r.get('captured_at') and begin<=float(r['captured_at'])<end]
        source_info=_read_json(out/f'{stream_name}.source.json',{})
        result['streams'][stream_name]={
            'type':stream.get('type'),
            'source':stream.get('source'),
            'frames':len(capture_rows),
            'fps':len(capture_rows)/(end-begin),
            'status':source_info,
            'capture_csv':str(capture_path)}
    result['capture_fps_by_stream']={name:data['fps'] for name,data in result['streams'].items()}
    camera_name=cfg['routes']['mediapi']

    result['camera']=result['streams'].get(camera_name,{}).get('status',{}) if camera_name else {}
    evidence={}
    for name,pid in pids.items():
        proc=Path('/proc')/str(pid)
        fds={}
        try:
            for fd in (proc/'fd').iterdir():
                try:
                    target=os.readlink(fd)
                    if '/dev/video' in target:fds[fd.name]=target
                except (FileNotFoundError,OSError):pass
            maps=(proc/'maps').read_text()
        except FileNotFoundError:
            maps=''
        libraries=sorted({line.split()[-1] for line in maps.splitlines() if any(x in line for x in ['libspacemit_ep','libonnxruntime','libv4l2_linlon','libspacemit_mpp','libOpenCL','libPVR','libspert'])})
        evidence[name]={'device_fds':fds,'libraries':libraries,'memory':_read_json(out/(name+'.memory.json'),{})}
    result['runtime_evidence']=evidence
    camera_owners={}
    for stream in cfg['streams']:
        if stream['type'] != 'camera':
            continue
        device=str(Path(stream['source']).resolve())
        owners=sorted(name for name,row in evidence.items()
                      if any(str(Path(target).resolve())==device for target in row['device_fds'].values()))
        camera_owners[stream['name']]={'device':device,'owners':owners,
            'verified':owners==[f"source:{stream['name']}"]}
    result['camera_owners']=camera_owners
    result['camera_source_owner_verified']=bool(camera_owners) and all(row['verified'] for row in camera_owners.values())
    result['single_camera_owner_verified']=len(camera_owners)==1 and result['camera_source_owner_verified']
    result['payload_checks']={stream['name']:_read_json(out/f"{stream['name']}.payload-check.json",{}) for stream in cfg['streams']}
    payload_path=out/'payload-check.json'
    result['payload_check']=_read_json(payload_path,{})
    result['all_20fps']=all(r['fps']>=cfg['pipeline']['target_fps'] and r['binding_verified'] for r in result['results'].values())
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='config.json');parser.add_argument('--duration',type=float,default=0);parser.add_argument('--no-display',action='store_true');args=parser.parse_args()
    cfg=load(args.config)
    if args.no_display:cfg['display']['enabled']=False
    if cfg['display']['enabled'] and not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):
        raise RuntimeError('Run on board desktop or set DISPLAY/XAUTHORITY')
    ctx=mp.get_context('spawn');stop=ctx.Event();start=ctx.Event();events=ctx.Queue()
    stream_names=[stream['name'] for stream in cfg['streams']]
    consumers={stream_name:[] for stream_name in stream_names}
    for name,stream_name in cfg['routes'].items():
        if stream_name not in consumers:raise ValueError(f'{name} references unknown stream {stream_name}')
        consumers[stream_name].append(name)
    shared={}
    for stream_name in stream_names:
        stream=stream_config(cfg,stream_name)
        shared[stream_name]=SharedFrames(ctx,int(stream['width']),int(stream['height']),cfg['display']['preview_width'],cfg['pipeline']['shared_slots'],consumers=consumers[stream_name])
    out=ROOT/cfg['metrics']['output_dir']/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f');out.mkdir(parents=True)
    (out/'config.used.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n')
    signal.signal(signal.SIGINT,lambda *a:stop.set());signal.signal(signal.SIGTERM,lambda *a:stop.set())
    workers={}
    for name in WORKERS:
        route=cfg['routes'][name]
        workers[name]=ctx.Process(target=model_worker,args=(name,cfg,shared[route],stop,events,str(out),route),name=name)
    for stream_name in stream_names:
        workers[f'source:{stream_name}']=ctx.Process(target=capture_source,args=(stream_name,cfg,shared[stream_name],stop,start,events,str(out)),name=f'source-{stream_name}')
    ready={};sources_ready={};last_status={};benchmark_begin=None;before=None;error=None;boot=time.monotonic();last_state_write=0;sources_started=None
    try:
        original_preload=os.environ.get('LD_PRELOAD')
        for name,p in workers.items():
            if name.startswith('source:'):
                os.environ.pop('LD_PRELOAD',None)
            else:
                os.environ['LD_PRELOAD']=str(ROOT/'build'/('libhand_ort.so' if MODEL_TYPES[name]=='mediapi' else 'liball_yolo.so'))
            p.start()
        if original_preload is None:os.environ.pop('LD_PRELOAD',None)
        else:os.environ['LD_PRELOAD']=original_preload
        pids={name:p.pid for name,p in workers.items()};(out/'run.json').write_text(json.dumps({'parent_pid':os.getpid(),'pids':pids,'output_dir':str(out)},indent=2)+'\n')
        print('OUTPUT '+str(out),flush=True);print('PIDS '+json.dumps(pids),flush=True)
        while not stop.is_set():
            try:message=events.get(timeout=.2)
            except queue.Empty:message=None
            if message:
                print(json.dumps(message,ensure_ascii=False),flush=True)
                if message['kind']=='ready':
                    ready[message['name']]=message
                    if len(ready)==len(WORKERS):start.set()
                elif message['kind']=='source':
                    sources_ready[message['source']]=message
                    if len(sources_ready)==len(stream_names):sources_started=time.monotonic()
                elif message['kind']=='progress':last_status[message['name']]=message
                elif message['kind']=='capture':last_status[f"source:{message['source']}"]=message
                elif message['kind']=='error':error=message;stop.set()
            for name,p in workers.items():
                if p.exitcode is not None and not stop.is_set():
                    error={'name':name,'error':f'Unexpected exit {p.exitcode}'};stop.set()
            if time.monotonic()-boot>90 and (len(ready)<len(WORKERS) or len(sources_ready)<len(stream_names)):
                error={'error':f'Startup exceeded 90 seconds (models={sorted(ready)}, sources={sorted(sources_ready)})'};stop.set()
            if len(ready)==len(WORKERS) and len(sources_ready)==len(stream_names) and benchmark_begin is None:
                if sources_started is not None and time.monotonic()-sources_started>=cfg['metrics']['warmup_s']:
                    benchmark_begin=time.monotonic();before={k:snapshot(workers[k].pid) for k in ready};print('BENCHMARK_STARTED',flush=True)
            if benchmark_begin is not None and time.monotonic()-benchmark_begin>=cfg['metrics']['sample_s']:
                end=time.monotonic();after={k:snapshot(workers[k].pid) for k in ready}
                s=summary(out,cfg,benchmark_begin,end,before,after,pids);s['all_processes_alive']=all(p.is_alive() for p in workers.values())
                (out/'thread-window.json').write_text(json.dumps({'before':before,'after':after},indent=2)+'\n')
                (out/'summary.json').write_text(json.dumps(s,indent=2,ensure_ascii=False)+'\n');print('BENCHMARK '+json.dumps(s,ensure_ascii=False),flush=True)
                benchmark_begin=end;before=after
                with (out/'summary-history.jsonl').open('a') as history:history.write(json.dumps(s,ensure_ascii=False)+'\n')
            if time.monotonic()-last_state_write>=1:
                (out/'status.json').write_text(json.dumps({'ready':list(ready),'sources_ready':list(sources_ready),'processes':{k:p.is_alive() for k,p in workers.items()},'progress':last_status,'capture_count':{k:v.capture_count.value for k,v in shared.items()},'prepared_count':{k:v.prepared_count.value for k,v in shared.items()}},indent=2,ensure_ascii=False)+'\n')
                last_state_write=time.monotonic()
            if args.duration and sources_started is not None and time.monotonic()-sources_started>=args.duration:
                stop.set()
    finally:
        stop.set();start.set()
        for frames in shared.values():
            for event in frames.events.values():event.set()
        for p in workers.values():p.join(timeout=15)
        stuck=[name for name,p in workers.items() if p.is_alive()]
        for name in stuck:workers[name].terminate();workers[name].join(5)
        (out/'exit.json').write_text(json.dumps({'error':error,'stuck_workers':stuck,'exitcodes':{k:p.exitcode for k,p in workers.items()}},indent=2,ensure_ascii=False)+'\n')
    return 1 if error or stuck else 0
if __name__=='__main__':raise SystemExit(main())
