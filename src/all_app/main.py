import argparse,csv,datetime,json,multiprocessing as mp,os,queue,re,signal,time
from pathlib import Path
from .configuration import ROOT,load
from .shared import SharedFrames
from .workers import capture,model_worker
from .acceptance import ep_activity

def snapshot(pid):
    result={}
    for task in (Path('/proc')/str(pid)/'task').iterdir():
        try:
            raw=(task/'stat').read_text().rsplit(')',1)[1].split();status=(task/'status').read_text()
            allowed=re.search(r'^Cpus_allowed_list:\s*(.+)$',status,re.M).group(1)
            result[task.name]={'allowed':allowed,'ticks':int(raw[11])+int(raw[12]),'cpu':int(raw[36]),'starttime':int(raw[19])}
        except FileNotFoundError:pass
    return result

def summary(out,cfg,begin,end,before,after,pids):
    result={'started_monotonic':begin,'ended_monotonic':end,'seconds':end-begin,'display_enabled':cfg['display']['enabled'],'single_camera':True,'mode':'independent latest frame','pids':pids,'results':{}}
    for name in ['yolov8n','yolov8s','mediapi']:
        time_key='display_submitted_at' if cfg['display']['enabled'] else 'completed_at'
        with (out/(name+'.csv')).open() as f:rows=[r for r in csv.DictReader(f) if r.get(time_key) and begin<=float(r[time_key])<end]
        expected=sorted(int(x) for x in cfg[name]['ep_affinity'].split(';'))
        binding=ep_activity(before[name],after[name],expected)
        dist={str(i):sum(int(r['objects'])==i for r in rows) for i in range(3)} if name=='mediapi' else None
        infer_path=out/(name+'.inference.csv')
        with infer_path.open() as f:infer_rows=[r for r in csv.DictReader(f) if r.get('inference_completed_at') and begin<=float(r['inference_completed_at'])<end]
        if rows:
            sequences=[int(row['sequence']) for row in rows]
            if any(b<=a for a,b in zip(sequences,sequences[1:])):raise RuntimeError(f'{name} frame sequence failed')
        result['results'][name]={'sequence_strictly_increasing':True,'inferred_frames':len(infer_rows),'inference_fps':len(infer_rows)/(end-begin),'frames':len(rows),'fps':len(rows)/(end-begin),'requested_ep_cpus':expected,**binding,'mean_infer_ms':sum(float(r['infer_ms']) for r in rows)/max(1,len(rows)),'mean_draw_ms':sum(float(r['draw_ms']) for r in rows)/max(1,len(rows)),'mean_latency_ms':sum(float(r['latency_ms']) for r in rows)/max(1,len(rows)),'first_sequence':int(rows[0]['sequence']) if rows else None,'last_sequence':int(rows[-1]['sequence']) if rows else None,'hand_distribution':dist}
    capture_rows=[]
    with (out/'capture.csv').open() as f:capture_rows=[r for r in csv.DictReader(f) if r.get('captured_at') and begin<=float(r['captured_at'])<end]
    result['capture_frames']=len(capture_rows);result['capture_fps']=len(capture_rows)/(end-begin)
    result['camera']=json.loads((out/'camera.json').read_text())
    evidence={}
    for name,pid in pids.items():
        proc=Path('/proc')/str(pid)
        fds={}
        for fd in (proc/'fd').iterdir():
            try:
                target=os.readlink(fd)
                if '/dev/video' in target:fds[fd.name]=target
            except (FileNotFoundError,OSError):pass
        maps=(proc/'maps').read_text()
        libraries=sorted({line.split()[-1] for line in maps.splitlines() if any(x in line for x in ['libspacemit_ep','libonnxruntime','libv4l2_linlon','libspacemit_mpp','libOpenCL','libPVR','libspert'])})
        evidence[name]={'device_fds':fds,'libraries':libraries}
    result['runtime_evidence']=evidence
    owners=[name for name,row in evidence.items() if cfg['camera']['device'] in row['device_fds'].values()]
    result['single_camera_owner_verified']=owners==['capture']
    result['payload_check']=json.loads((out/'payload-check.json').read_text())
    result['all_20fps']=all(r['fps']>=cfg['pipeline']['target_fps'] and r['binding_verified'] for r in result['results'].values())
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='config.json');parser.add_argument('--duration',type=float,default=0);parser.add_argument('--no-display',action='store_true');args=parser.parse_args()
    cfg=load(args.config)
    if args.no_display:cfg['display']['enabled']=False
    if cfg['display']['enabled'] and not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):raise RuntimeError('Run on board desktop or set DISPLAY/XAUTHORITY')
    ctx=mp.get_context('spawn');stop=ctx.Event();start=ctx.Event();events=ctx.Queue()
    cam=cfg['camera'];shared=SharedFrames(ctx,cam['width'],cam['height'],cfg['display']['preview_width'],cfg['pipeline']['shared_slots'])
    out=ROOT/cfg['metrics']['output_dir']/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f');out.mkdir(parents=True)
    (out/'config.used.json').write_text(json.dumps(cfg,indent=2)+'\n')
    signal.signal(signal.SIGINT,lambda *a:stop.set());signal.signal(signal.SIGTERM,lambda *a:stop.set())
    workers={name:ctx.Process(target=model_worker,args=(name,cfg,shared,stop,events,str(out)),name=name) for name in ['yolov8n','yolov8s','mediapi']}
    workers['capture']=ctx.Process(target=capture,args=(cfg,shared,stop,start,events,str(out)),name='capture')
    ready={};camera_ready=False;last_status={};benchmark_begin=None;before=None;error=None;boot=time.monotonic();samples=[];last_state_write=0
    try:
        original_preload=os.environ.get('LD_PRELOAD')
        for name,p in workers.items():
            if name=='capture':os.environ.pop('LD_PRELOAD',None)
            else:os.environ['LD_PRELOAD']=str(ROOT/'build'/('libhand_ort.so' if name=='mediapi' else 'liball_yolo.so'))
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
                    if len(ready)==3:start.set()
                elif message['kind']=='camera':camera_ready=True;camera_time=time.monotonic()
                elif message['kind']=='progress':last_status[message['name']]=message
                elif message['kind']=='error':error=message;stop.set()
            for name,p in workers.items():
                if p.exitcode is not None and not stop.is_set():error={'name':name,'error':f'Unexpected exit {p.exitcode}'};stop.set()
            if time.monotonic()-boot>90 and not camera_ready:error={'error':'Startup exceeded 90 seconds'};stop.set()
            if camera_ready and benchmark_begin is None and time.monotonic()-camera_time>=cfg['metrics']['warmup_s']:
                benchmark_begin=time.monotonic();before={k:snapshot(workers[k].pid) for k in ready};print('BENCHMARK_STARTED',flush=True)
            if benchmark_begin is not None and time.monotonic()-benchmark_begin>=cfg['metrics']['sample_s']:
                end=time.monotonic();after={k:snapshot(workers[k].pid) for k in ready}
                s=summary(out,cfg,benchmark_begin,end,before,after,pids);s['all_processes_alive']=all(p.is_alive() for p in workers.values())
                (out/'thread-window.json').write_text(json.dumps({'before':before,'after':after},indent=2)+'\n')
                (out/'summary.json').write_text(json.dumps(s,indent=2)+'\n');print('BENCHMARK '+json.dumps(s),flush=True)
                benchmark_begin=end;before=after
                (out/'summary-history.jsonl').open('a').write(json.dumps(s)+'\n')
            if time.monotonic()-last_state_write>=1:
                (out/'status.json').write_text(json.dumps({'ready':list(ready),'camera_ready':camera_ready,'processes':{k:p.is_alive() for k,p in workers.items()},'progress':last_status,'capture_count':shared.capture_count.value,'prepared_count':shared.prepared_count.value},indent=2)+'\n')
                last_state_write=time.monotonic()
            if args.duration and camera_ready and time.monotonic()-camera_time>=args.duration:stop.set()
    finally:
        stop.set();start.set()
        for event in shared.events.values():event.set()
        for p in workers.values():p.join(timeout=15)
        stuck=[name for name,p in workers.items() if p.is_alive()]
        for name in stuck:workers[name].terminate();workers[name].join(5)
        (out/'exit.json').write_text(json.dumps({'error':error,'stuck_workers':stuck,'exitcodes':{k:p.exitcode for k,p in workers.items()}},indent=2)+'\n')
    return 1 if error or stuck else 0
if __name__=='__main__':raise SystemExit(main())
