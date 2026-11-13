"""Development lifecycle/acceptance checks; the C++ runtime never imports this."""
import ctypes as C
import json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/acceptance'
env=os.environ.copy();env.update(DISPLAY=':0',XAUTHORITY='/home/spacemit/.Xauthority',XDG_RUNTIME_DIR='/run/user/1000',WAYLAND_DISPLAY='wayland-0')
def wait_run(log,timeout=90):
 end=time.monotonic()+timeout
 while time.monotonic()<end:
  if log.exists():
   lines=log.read_text(errors='replace').splitlines();paths=[l[7:] for l in lines if l.startswith('OUTPUT ')]
   if paths:return Path(paths[0])
  time.sleep(.05)
 raise RuntimeError('no output directory')
def wait_sources(run,p,timeout=90):
 end=time.monotonic()+timeout
 while time.monotonic()<end:
  if p.poll() is not None:raise RuntimeError('process exited before cameras ready: '+str(p.returncode))
  if all((run/('ready-source-'+s+'.json')).exists() for s in ['camera','camera2']):return
  time.sleep(.05)
 raise RuntimeError('cameras not ready')
def clean(run):
 exit=json.loads((run/'exit.json').read_text());assert not exit['stuck_workers'],exit
 pids=json.loads((run/'run.json').read_text())['pids'];assert all(not Path('/proc/'+str(p)).exists() for p in pids.values()),pids
 leftovers=list(Path('/dev/shm').glob('cpp_all_'+str(json.loads((run/'run.json').read_text())['parent_pid'])+'_*'));assert not leftovers,leftovers
 return exit

def window_event(kind):
 lib=C.CDLL('libX11.so.6');lib.XOpenDisplay.restype=C.c_void_p;lib.XOpenDisplay.argtypes=[C.c_char_p];display=lib.XOpenDisplay(b':0');assert display
 lib.XDefaultRootWindow.argtypes=[C.c_void_p];lib.XDefaultRootWindow.restype=C.c_ulong
 lib.XQueryTree.argtypes=[C.c_void_p,C.c_ulong,C.POINTER(C.c_ulong),C.POINTER(C.c_ulong),C.POINTER(C.POINTER(C.c_ulong)),C.POINTER(C.c_uint)]
 lib.XFetchName.argtypes=[C.c_void_p,C.c_ulong,C.POINTER(C.c_char_p)];lib.XFree.argtypes=[C.c_void_p]
 def search(window):
  name=C.c_char_p();lib.XFetchName(display,window,C.byref(name));text=name.value.decode(errors='replace') if name.value else ''
  if name.value:lib.XFree(name)
  if text.startswith('MediaPipe [camera]'):return window
  root,parent=C.c_ulong(),C.c_ulong();children=C.POINTER(C.c_ulong)();count=C.c_uint()
  if lib.XQueryTree(display,window,C.byref(root),C.byref(parent),C.byref(children),C.byref(count)):
   ids=[children[i] for i in range(count.value)]
   if children:lib.XFree(children)
   for child in ids:
    found=search(child)
    if found:return found
  return 0
 window=search(lib.XDefaultRootWindow(display));assert window,'no matching C++ MediaPipe window'
 lib.XInternAtom.argtypes=[C.c_void_p,C.c_char_p,C.c_int];lib.XInternAtom.restype=C.c_ulong
 lib.XSendEvent.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_long,C.c_void_p];lib.XFlush.argtypes=[C.c_void_p]
 if kind=='close':
  class Client(C.Structure):_fields_=[('type',C.c_int),('serial',C.c_ulong),('send',C.c_int),('display',C.c_void_p),('window',C.c_ulong),('message',C.c_ulong),('format',C.c_int),('data',C.c_long*5)]
  event=Client();event.type=33;event.send=1;event.display=display;event.window=window;event.message=lib.XInternAtom(display,b'WM_PROTOCOLS',0);event.format=32;event.data[0]=lib.XInternAtom(display,b'WM_DELETE_WINDOW',0)
  lib.XSendEvent(display,window,0,0,C.byref(event))
 else:
  class Key(C.Structure):_fields_=[('type',C.c_int),('serial',C.c_ulong),('send',C.c_int),('display',C.c_void_p),('window',C.c_ulong),('root',C.c_ulong),('subwindow',C.c_ulong),('time',C.c_ulong),('x',C.c_int),('y',C.c_int),('x_root',C.c_int),('y_root',C.c_int),('state',C.c_uint),('keycode',C.c_uint),('same_screen',C.c_int)]
  lib.XStringToKeysym.argtypes=[C.c_char_p];lib.XStringToKeysym.restype=C.c_ulong;lib.XKeysymToKeycode.argtypes=[C.c_void_p,C.c_ulong];lib.XKeysymToKeycode.restype=C.c_uint
  event=Key();event.type=2;event.send=1;event.display=display;event.window=window;event.root=lib.XDefaultRootWindow(display);event.keycode=lib.XKeysymToKeycode(display,lib.XStringToKeysym(b'q' if kind=='q' else b'Escape'));event.same_screen=1
  lib.XSendEvent(display,window,1,1,C.byref(event));event.type=3;lib.XSendEvent(display,window,1,2,C.byref(event))
 lib.XFlush(display)

def main():
 reports=[]
 for mode in ['sigint','worker_failure','close','q','esc']:
  log=OUT/('lifecycle-'+mode+'.log')
  with log.open('w') as f:
   p=subprocess.Popen(['./run_cpp.sh'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   try:
    run=wait_run(log);wait_sources(run,p);time.sleep(1)
    if mode=='sigint':p.send_signal(signal.SIGINT)
    elif mode=='worker_failure':pid=json.loads((run/'run.json').read_text())['pids']['mediapi'];os.kill(pid,signal.SIGKILL)
    else:window_event(mode)
    code=p.wait(timeout=25);exit=clean(run)
    assert code==(1 if mode=='worker_failure' else 0),(mode,code,exit)
    if mode!='worker_failure':assert all(x==0 for x in exit['exitcodes'].values()),exit
    reports.append({'mode':mode,'returncode':code,'run':str(run),'exit':exit});print('PASS',mode,code,flush=True)
   finally:
    if p.poll() is None:p.send_signal(signal.SIGTERM);p.wait(timeout=25)
 (OUT/'lifecycle-results.json').write_text(json.dumps(reports,indent=2)+'\n')
if __name__=='__main__':main()
