"""Development lifecycle/acceptance checks; the C++ runtime never imports this."""
import ctypes as C
import json,os,signal,struct,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/acceptance'
env=os.environ.copy();env.update(QT_QPA_PLATFORM='xcb',DISPLAY=':0',XAUTHORITY='/home/spacemit/.Xauthority',XDG_RUNTIME_DIR='/run/user/1000',WAYLAND_DISPLAY='wayland-0')
def wait_run(p,timeout=90):
 end=time.monotonic()+timeout
 while time.monotonic()<end:
  if p.poll() is not None:raise RuntimeError('process exited before workers ready: '+str(p.returncode))
  try:children=(Path('/proc')/str(p.pid)/'task'/str(p.pid)/'children').read_text().split()
  except FileNotFoundError:children=[]
  roles={}
  for child in children:
   try:args=(Path('/proc')/child/'cmdline').read_bytes().decode().split('\0')
   except FileNotFoundError:continue
   if '--role' in args:roles[args[args.index('--role')+1]]=int(child)
  if len(roles)==8:return {'parent_pid':p.pid,'pids':roles}
  time.sleep(.05)
 raise RuntimeError('workers not ready')
def wait_sources(run,p,timeout=90):
 end=time.monotonic()+timeout
 control=Path('/dev/shm')/('cpp_all_'+str(p.pid)+'_control')
 while time.monotonic()<end:
  if p.poll() is not None:raise RuntimeError('process exited before cameras ready: '+str(p.returncode))
  try:
   magic,models,sources,stop=struct.unpack_from('=4I',control.read_bytes())
   if magic==0x43504332 and models==0x3f and sources==3 and not stop:return
  except FileNotFoundError:pass
  time.sleep(.05)
 raise RuntimeError('cameras not ready')
def clean(run):
 pids=run['pids'];assert all(not Path('/proc/'+str(p)).exists() for p in pids.values()),pids
 leftovers=list(Path('/dev/shm').glob('cpp_all_'+str(run['parent_pid'])+'_*'));assert not leftovers,leftovers
 return {'resources_released':True}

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
 OUT.mkdir(parents=True,exist_ok=True)
 reports=[]
 for mode in ['sigint','worker_failure','close','q','esc']:
  log=OUT/('lifecycle-'+mode+'.log')
  with log.open('w') as f:
   p=subprocess.Popen(['./run_cpp.sh'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   try:
    run=wait_run(p);wait_sources(run,p);time.sleep(1)
    if mode=='sigint':p.send_signal(signal.SIGINT)
    elif mode=='worker_failure':pid=run['pids']['mediapi'];os.kill(pid,signal.SIGKILL)
    else:window_event(mode)
    code=p.wait(timeout=25);exit=clean(run)
    assert code==(1 if mode=='worker_failure' else 0),(mode,code,exit)
    reports.append({'mode':mode,'returncode':code,'run':run,'exit':exit});print('PASS',mode,code,flush=True)
   finally:
    if p.poll() is None:p.send_signal(signal.SIGTERM);p.wait(timeout=25)
 (OUT/'lifecycle-results.json').write_text(json.dumps(reports,indent=2)+'\n')
if __name__=='__main__':main()
