import ctypes as C
import csv,json,os,time,traceback,threading
from pathlib import Path
import numpy as np
from .configuration import ROOT,MODEL_TYPES


def bind_cpu():
    os.sched_setaffinity(0,set(range(8)))


def load_library(name):
    return C.CDLL(str(ROOT/'build'/name),mode=C.RTLD_GLOBAL)


def setup_function(lib,name,result,args):
    f=getattr(lib,name);f.restype=result;f.argtypes=args;return f


def stream_config(cfg, stream_name):
    streams=cfg['streams']
    if isinstance(streams, dict):
        return streams[stream_name]
    for stream in streams:
        if stream.get('name') == stream_name:
            return stream
    raise KeyError(f'Unknown stream: {stream_name}')


def source_kind(stream):
    kind=stream.get('type') or stream.get('kind')
    if kind:
        return kind
    source=str(stream.get('source',''))
    return 'camera' if source.startswith(('/dev/video', '/dev/v4l/')) or source.isdigit() else 'file'


def _setup_gpu(lib):
    setup_function(lib,'gp_create',C.c_void_p,[C.c_int,C.c_int])
    setup_function(lib,'gp_run',C.c_int,[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_size_t,C.POINTER(C.c_float),C.POINTER(C.c_int),C.POINTER(C.c_int),C.POINTER(C.c_double)])
    setup_function(lib,'gp_error',C.c_char_p,[])
    setup_function(lib,'gp_device',C.c_char_p,[C.c_void_p])
    setup_function(lib,'gp_close',None,[C.c_void_p])


def resize_nv12_preview(cv2,nv12,width,height,preview,scratch):
    """Resize luma and interleaved UV independently before small BGR conversion."""
    ph,pw=preview.shape[:2]
    cv2.resize(nv12[:height,:width],(pw,ph),dst=scratch[:ph],interpolation=cv2.INTER_AREA)
    # NV12 chroma bytes are U,V pairs. Treating them as one gray row blends
    # U with V and can turn a saturated scene into incorrect preview colors.
    source_uv=nv12[height:height+height//2,:width].reshape(height//2,width//2,2)
    target_uv=scratch[ph:].reshape(ph//2,pw//2,2)
    cv2.resize(source_uv,(pw//2,ph//2),dst=target_uv,interpolation=cv2.INTER_AREA)
    cv2.cvtColor(scratch,cv2.COLOR_YUV2BGR_NV12,dst=preview)


def capture_source(stream_name,cfg,shared,stop,start,events,out):
    handle=gpu=None;lib=None;kind=None;read_fn=None;close_fn=None;status_fn=None
    try:
        bind_cpu()
        lib=load_library('liball_camera.so')
        import cv2
        cv2.setNumThreads(1)
        _setup_gpu(lib)
        stream=stream_config(cfg,stream_name)
        kind=source_kind(stream)
        decoder=stream.get('decoder','vpu')
        if kind == 'camera':
            setup_function(lib,'cam_open',C.c_void_p,[C.c_char_p,C.c_int,C.c_int,C.c_int,C.c_char_p])
            setup_function(lib,'cam_read',C.c_int,[C.c_void_p,C.c_void_p,C.c_size_t,C.POINTER(C.c_double),C.c_int])
            setup_function(lib,'cam_error',C.c_char_p,[])
            setup_function(lib,'cam_status',C.c_char_p,[C.c_void_p])
            setup_function(lib,'cam_close',None,[C.c_void_p])
            source=str(stream['source'])
            width=int(stream['width']);height=int(stream['height']);fps=int(stream['fps'])
            open_fn=lambda: lib.cam_open(source.encode(),width,height,fps,str(decoder).encode())
            read_fn=lib.cam_read;close_fn=lib.cam_close;status_fn=lib.cam_status
            error_fn=lib.cam_error
        elif kind == 'file':
            setup_function(lib,'file_open',C.c_void_p,[C.c_char_p,C.c_int,C.c_char_p])
            setup_function(lib,'file_read',C.c_int,[C.c_void_p,C.c_void_p,C.c_size_t,C.POINTER(C.c_double),C.c_int])
            setup_function(lib,'file_error',C.c_char_p,[])
            setup_function(lib,'file_status',C.c_char_p,[C.c_void_p])
            setup_function(lib,'file_close',None,[C.c_void_p])
            source=str(stream['source'])
            loop=1 if stream.get('loop',True) else 0
            open_fn=lambda: lib.file_open(source.encode(),loop,str(decoder).encode())
            read_fn=lib.file_read;close_fn=lib.file_close;status_fn=lib.file_status
            error_fn=lib.file_error
            width=int(stream.get('width',0));height=int(stream.get('height',0));fps=int(stream.get('fps',0))
        else:
            raise ValueError(f'Unsupported stream type: {kind}')
        while not stop.is_set() and not start.wait(.2):
            pass
        if stop.is_set():
            return
        handle=open_fn()
        if not handle:
            raise RuntimeError(error_fn().decode(errors='replace'))
        info=json.loads(status_fn(handle).decode())
        actual_width=int(info.get('width',width));actual_height=int(info.get('height',height))
        actual_fps=float(info.get('fps',fps or 0))
        if width and actual_width != width or height and actual_height != height:
            raise RuntimeError(f'{stream_name} dimensions mismatch: configured {width}x{height}, actual {actual_width}x{actual_height}')
        if actual_width <= 0 or actual_height <= 0 or actual_width % 2 or actual_height % 2:
            raise RuntimeError(f'{stream_name} has invalid NV12 dimensions {actual_width}x{actual_height}')
        width,height=actual_width,actual_height
        consumer_types={MODEL_TYPES[name] for name in shared.consumers}
        prepare_tensor=bool(consumer_types & {'yolov8n','yolov8s'})
        if stream.get('prepare_tensor',False):
            prepare_tensor=True
        if prepare_tensor:
            gpu=lib.gp_create(640,640)
            if not gpu:
                raise RuntimeError(lib.gp_error().decode(errors='replace'))
        info.update({'stream':stream_name,'kind':kind,'source':source,'prepare_tensor':prepare_tensor})
        if gpu:
            info['gpu']=lib.gp_device(gpu).decode(errors='replace')
        source_path=Path(out,f'{stream_name}.source.json')
        source_path.write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
        if stream_name == 'camera':
            Path(out,'camera.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
        events.put({'kind':'source','source':stream_name,'info':info,'pid':os.getpid()})
        nv12=np.empty((height*3//2,width),np.uint8)
        need_preview=bool(cfg['display']['enabled'])
        need_full_bgr='mediapi' in consumer_types
        # YOLO-only sources do not need a full-resolution BGR copy. Downsample
        # the NV12 planes first and convert only the small desktop preview.
        preview_nv12=None
        if need_preview and not need_full_bgr:
            preview_nv12=np.empty((shared.ph*3//2,shared.pw),np.uint8)
        scale=C.c_float();px=C.c_int();py=C.c_int();gpu_ms=C.c_double();pts=C.c_double()
        seq=0;last_report=time.monotonic();timeouts=0;next_frame=time.monotonic()
        prepare_fps=float(cfg['pipeline'].get('prepare_fps',actual_fps or 30))
        # A file appsink is clock-paced and drops stale samples; the same bounded
        # cadence keeps camera and file routes from spending CPU on unused frames.
        with Path(out,f'{stream_name}.capture.csv').open('w',buffering=1) as f:
            writer=csv.writer(f)
            writer.writerow(['sequence','captured_at','source_pts_ms','gpu_ms','prepare_ms','published'])
            while not stop.is_set():
                delay=next_frame-time.monotonic()
                if delay>0 and stop.wait(delay):
                    break
                next_frame=max(next_frame+1/prepare_fps,time.monotonic())
                ok=read_fn(handle,nv12.ctypes.data,nv12.nbytes,C.byref(pts),1000)
                if ok == 2:
                    events.put({'kind':'eof','source':stream_name,'pid':os.getpid(),'sequence':seq})
                    break
                if ok < 0:
                    raise RuntimeError(error_fn().decode(errors='replace'))
                if ok == 0:
                    timeouts+=1
                    if timeouts >= 10:
                        raise RuntimeError(f'{stream_name} timed out for 10 seconds')
                    continue
                timeouts=0;captured=time.monotonic()
                with shared.capture_count.get_lock():
                    shared.capture_count.value+=1
                slot=shared.reserve(seq)
                published=False
                if slot is not None:
                    try:
                        tensor=slot['arrays']['tensor']
                        if prepare_tensor:
                            if lib.gp_run(gpu,nv12.ctypes.data,width,height,tensor.ctypes.data,tensor.size,C.byref(scale),C.byref(px),C.byref(py),C.byref(gpu_ms)):
                                raise RuntimeError(lib.gp_error().decode(errors='replace'))
                        bgr=slot['arrays']['bgr'];preview=slot['arrays']['preview']
                        if need_full_bgr:
                            cv2.cvtColor(nv12,cv2.COLOR_YUV2BGR_NV12,dst=bgr)
                            if need_preview:
                                cv2.resize(bgr,(shared.pw,shared.ph),dst=preview,interpolation=cv2.INTER_LINEAR)
                        elif need_preview:
                            resize_nv12_preview(cv2,nv12,width,height,preview,preview_nv12)
                        if seq == 0:
                            # Decode one validation image even in headless YOLO
                            # runs; do not mistake untouched BGR storage for a frame.
                            validation=bgr if need_full_bgr else (preview if need_preview else cv2.cvtColor(nv12,cv2.COLOR_YUV2BGR_NV12))
                            cv2.imwrite(str(Path(out,f'{stream_name}.first.png')),validation)
                            payload={'source':source,'bgr_mean':float(validation.mean()),'bgr_std':float(validation.std()),'nv12_min':int(nv12.min()),'nv12_max':int(nv12.max()),'frame_sequence':seq}
                            Path(out,f'{stream_name}.payload-check.json').write_text(json.dumps(payload,indent=2)+'\n')
                            if stream_name == 'camera':
                                Path(out,'payload-check.json').write_text(json.dumps(payload,indent=2)+'\n')
                        shared.commit(slot,captured,pts.value,scale.value,px.value,py.value,gpu_ms.value)
                        published=True
                    except BaseException:
                        shared.abort(slot)
                        raise
                writer.writerow([seq,captured,pts.value,gpu_ms.value,(time.monotonic()-captured)*1000,int(published)])
                seq+=1
                if time.monotonic()-last_report>=2:
                    events.put({'kind':'capture','source':stream_name,'count':seq,'published':shared.prepared_count.value,'dropped_before_publish':shared.skipped_publish.value,'time':time.monotonic(),'pid':os.getpid()})
                    last_report=time.monotonic()
        final=json.loads(status_fn(handle).decode())
        final.update({'stream':stream_name,'kind':kind,'source':source})
        Path(out,f'{stream_name}.source.final.json').write_text(json.dumps(final,indent=2,ensure_ascii=False)+'\n')
    except BaseException as e:
        events.put({'kind':'error','name':f'source:{stream_name}','source':stream_name,'error':str(e),'trace':traceback.format_exc()})
        stop.set()
    finally:
        if gpu and lib:
            lib.gp_close(gpu)
        if handle and close_fn:
            close_fn(handle)


def capture(cfg,shared,stop,start,events,out,stream_name='camera'):
    return capture_source(stream_name,cfg,shared,stop,start,events,out)


def verify_yolo(lib,handle,config):
    from mediapi_hand.ep_affinity import worker_snapshot,compare_workers
    tensor=np.zeros((3,640,640),np.float32);boxes=np.empty((300,6),np.float32)
    def run():
        count=lib.yolo_run(handle,tensor.ctypes.data,tensor.size,config['conf'],1.,0,0,640,640,boxes.ctypes.data,300)
        if count<0:raise RuntimeError(lib.yolo_error().decode())
    run();before=worker_snapshot()
    for _ in range(5):run()
    return compare_workers(before,worker_snapshot(),[int(x) for x in config['ep_affinity'].split(';')])


class _LatestResult:
    """One owned result waiting for UI; replacement never blocks inference."""
    def __init__(self):
        self.condition=threading.Condition()
        self.pending=None
        self.closed=False
        self.replaced=0

    def put(self,packet):
        with self.condition:
            if self.closed:return False
            if self.pending is not None:self.replaced+=1
            self.pending=packet
            self.condition.notify()
            return True

    def take(self,timeout=.1):
        with self.condition:
            if self.pending is None and not self.closed:
                self.condition.wait(timeout)
            packet,self.pending=self.pending,None
            return packet

    def close(self):
        with self.condition:
            self.closed=True
            self.condition.notify_all()

    def dropped(self):
        with self.condition:return self.replaced


def model_worker(name,cfg,shared,stop,events,out,source_name=None):
    model=handle=lib=None;cv2=None;inference_thread=None;mailbox=_LatestResult()
    counts_lock=threading.Lock()
    counts={'inferred_frames':0,'inference_cpu_s':0.,'inference_wall_s':0.,
            'last_inferred_sequence':-1,'cancelled_results':0}
    error=None;shown=0;frames=0;window_created=False
    try:
        # EP discovers its own workers before this thread is restricted to X100.
        model_type=MODEL_TYPES[name]
        is_hand=model_type=='mediapi'
        lib=load_library('libhand_ort.so' if is_hand else 'liball_yolo.so')
        import cv2
        cv2.setNumThreads(1)
        config=cfg[name];display=cfg['display']['enabled']
        expected_cpus=sorted(int(cpu) for cpu in config['ep_affinity'].split(';'))
        if is_hand:
            from mediapi_hand.hand_pipeline import HandPipeline,draw_hands
            model=HandPipeline(config['models'],backend='spacemit',threads=config['intra_threads'],affinity=config['ep_affinity'],max_hands=2,detection_confidence=config['detection_confidence'],presence_confidence=config['presence_confidence'],tracking=config['tracking'],recheck_interval=config['recheck_interval'],nms_iou=config['nms_iou'],association_iou=config['association_iou'],cpu_optimization=config['cpu_optimization'],landmark_overlap=config['landmark_overlap'],landmark_batch=config['landmark_batch'])
            binding={k:getattr(model,k).binding for k in ['palm','landmark','landmark_batch'] if getattr(model,k,None) is not None}
            if not binding or not all(row['verified'] and sorted(row['observed_cpus'])==expected_cpus for row in binding.values()):
                raise RuntimeError(f'{name} actual EP binding differs from {expected_cpus}')
        else:
            setup_function(lib,'yolo_create',C.c_void_p,[C.c_char_p,C.c_int,C.c_char_p])
            setup_function(lib,'yolo_run',C.c_int,[C.c_void_p,C.c_void_p,C.c_size_t,C.c_float,C.c_float,C.c_int,C.c_int,C.c_int,C.c_int,C.c_void_p,C.c_size_t])
            setup_function(lib,'yolo_error',C.c_char_p,[]);setup_function(lib,'yolo_close',None,[C.c_void_p])
            handle=lib.yolo_create(config['model'].encode(),config['intra_threads'],config['ep_affinity'].encode())
            if not handle:raise RuntimeError(lib.yolo_error().decode())
            binding=verify_yolo(lib,handle,config)
            if not binding['verified'] or sorted(binding['observed_cpus'])!=expected_cpus:
                raise RuntimeError(f'{name} actual EP binding differs from {expected_cpus}')
        bind_cpu()
        memory_binding={}
        if cfg.get('pipeline',{}).get('hugepages',False):
            from .runtime_memory import advise_large_pages
            memory_binding=advise_large_pages()
            Path(out,name+'.memory.json').write_text(json.dumps(memory_binding,indent=2)+'\n')
        route=source_name or cfg.get('routes',{}).get(name,'camera')
        label={'mediapi':'MediaPipe','yolov8n':'YOLOv8n','yolov8s':'YOLOv8s'}[model_type]
        title=f"{label} [{route}] | EP{config['ep_affinity'].replace(';',',')}"
        if display:
            cv2.namedWindow(title,cv2.WINDOW_NORMAL|cv2.WINDOW_GUI_NORMAL)
            window_created=True
            cv2.resizeWindow(title,shared.pw,shared.ph);cv2.moveWindow(title,*cfg['display']['positions'][name])

        def infer_latest():
            nonlocal error
            last=-1
            try:
                bind_cpu()
                boxes=np.empty((300,6),np.float32) if not is_hand else None
                # Counts every completed inference, including replaced results.
                with Path(out,name+'.inference.csv').open('w',newline='',buffering=1) as f:
                    writer=csv.DictWriter(f,fieldnames=['sequence','captured_at',
                        'inference_started_at','inference_completed_at','infer_ms',
                        'objects','palm_runs','landmark_runs','skipped_input','palm_ms','landmark_ms','preprocess_ms','postprocess_ms','ep_wall_ms'])
                    writer.writeheader()
                    while not stop.is_set():
                        packet=shared.consume(name,last,stop,copy_preview=display)
                        if packet is None:break
                        try:
                            meta=packet['meta'];seq=int(meta[0])
                            if seq<=last:raise RuntimeError('Input sequence repeated or went backwards')
                            skipped=max(0,seq-last-1) if last>=0 else 0
                            started=time.monotonic();cpu_started=time.thread_time();extra={}
                            if is_hand:
                                hands,stats=model.process(packet['bgr']);count=len(hands)
                                extra={key:stats[key] for key in ['palm_runs','landmark_runs','palm_ms','landmark_ms','preprocess_ms','postprocess_ms','ep_wall_ms']}
                                detections=None
                            else:
                                count=lib.yolo_run(handle,packet['tensor'].ctypes.data,packet['tensor'].size,config['conf'],float(meta[3]),int(meta[4]),int(meta[5]),shared.width,shared.height,boxes.ctypes.data,300)
                                if count<0:raise RuntimeError(lib.yolo_error().decode())
                                # Next Run reuses boxes; transfer independent storage.
                                detections=boxes[:count].copy();hands=None
                        finally:
                            shared.release(packet)
                        done=time.monotonic();cpu_done=time.thread_time()
                        row=dict(sequence=seq,captured_at=float(meta[1]),
                            inference_started_at=started,inference_completed_at=done,
                            infer_ms=(done-started)*1000,objects=count,
                            skipped_input=skipped,**extra)
                        writer.writerow(row)
                        with counts_lock:
                            counts['inferred_frames']+=1
                            counts['inference_cpu_s']+=cpu_done-cpu_started
                            counts['inference_wall_s']+=done-started
                            counts['last_inferred_sequence']=seq
                        result={'row':row,'preview':packet['preview'],
                                'hands':hands,'boxes':detections}
                        last=seq
                        if stop.is_set() or not mailbox.put(result):
                            with counts_lock:counts['cancelled_results']+=1
                            break
            except BaseException as exc:
                error={'kind':'error','name':name,'source':route,'error':str(exc),
                       'trace':traceback.format_exc()}
                events.put(error);stop.set()
            finally:mailbox.close()

        inference_thread=threading.Thread(target=infer_latest,name=name+'-infer')
        inference_thread.start()
        events.put({'kind':'ready','name':name,'model_type':model_type,'source':route,'pid':os.getpid(),'binding':binding,'memory':memory_binding,
                    'pipeline':'inference thread + main-thread latest-result UI'})
        begin=time.monotonic();last_report=begin;last_displayed=-1
        with Path(out,name+'.csv').open('w',newline='',buffering=1) as f:
            writer=csv.DictWriter(f,fieldnames=['sequence','captured_at','inference_started_at','inference_completed_at','display_submitted_at','completed_at','infer_ms','draw_ms','latency_ms','objects','palm_runs','landmark_runs','skipped_input','palm_ms','landmark_ms','preprocess_ms','postprocess_ms','ep_wall_ms'])
            writer.writeheader()
            while not stop.is_set():
                result=mailbox.take(timeout=.05)
                if result is None:
                    if display:
                        key=cv2.waitKey(1)&255
                        if key in [ord('q'),27] or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                            stop.set()
                    if mailbox.closed:break
                    continue
                row=result['row'];seq=row['sequence']
                if seq<=last_displayed:raise RuntimeError('Display sequence repeated or went backwards')
                preview=result['preview'];count=row['objects'];draw_begin=time.monotonic()
                if display:
                    if is_hand:draw_hands(preview,result['hands'],shared.pw/shared.width,False)
                    else:
                        for box in result['boxes']:
                            x1,y1,x2,y2,score,cls=box;sx=shared.pw/shared.width;sy=shared.ph/shared.height
                            a=(int(x1*sx),int(y1*sy));b=(int(x2*sx),int(y2*sy))
                            cv2.rectangle(preview,a,b,(40,190,255),2)
                            text=f"{config['classes'][int(cls)]} {score:.2f}"
                            cv2.putText(preview,text,(a[0],max(38,a[1]-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,(40,190,255),1,cv2.LINE_AA)
                    elapsed=max(.001,time.monotonic()-begin)
                    with counts_lock:inferred=counts['inferred_frames']
                    cv2.rectangle(preview,(0,0),(shared.pw,30),(20,20,20),-1)
                    cv2.putText(preview,f'{name} [{route}] D {(shown+1)/elapsed:.1f} | I {inferred/elapsed:.1f} FPS | objects {count} | frame {seq}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
                    cv2.imshow(title,preview);submitted=time.monotonic();key=cv2.waitKey(1)&255;shown+=1
                    if key in [ord('q'),27] or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:stop.set()
                else:submitted=None
                end=time.monotonic();frames+=1;last_displayed=seq
                writer.writerow(dict(row,display_submitted_at=submitted,completed_at=end,
                    draw_ms=(end-draw_begin)*1000,latency_ms=(end-row['captured_at'])*1000))
                if end-last_report>=cfg['metrics']['report_interval_s']:
                    with counts_lock:progress=dict(counts)
                    events.put({'kind':'progress','name':name,'model_type':model_type,'source':route,'frames':frames,
                        'displayed':shown,'sequence':seq,'time':end,'fps':frames/(end-begin),
                        'inference_fps':progress['inferred_frames']/(end-begin),
                        'dropped_before_display':mailbox.dropped(),'pid':os.getpid(),**progress})
                    last_report=end
    except BaseException as e:
        error={'kind':'error','name':name,'error':str(e),'trace':traceback.format_exc()}
        events.put(error);stop.set()
    finally:
        # Do not delete sessions/scratch while native Run remains active. The
        # parent process join handles a genuinely stuck native call.
        stop.set();mailbox.close()
        if inference_thread is not None:inference_thread.join()
        if model is not None:model.close()
        if handle:lib.yolo_close(handle)
        if cv2 is not None and window_created:cv2.destroyAllWindows()
        with counts_lock:final_counts=dict(counts)
        events.put({'kind':'stopped','name':name,'source':source_name,'frames':frames,'displayed':shown,
                    'dropped_before_display':mailbox.dropped(),**final_counts})
