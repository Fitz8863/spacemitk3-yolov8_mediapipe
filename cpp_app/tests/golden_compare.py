"""Development-only Python/C++ differential check, never used by run_cpp.sh."""
import json,sys,os,subprocess
from pathlib import Path
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[2]
REFERENCE=Path(os.environ.get('PYTHON_GOLDEN_ROOT','/home/spacemit/projects/kehu_11.9/All'))
OUT=ROOT/'outputs/acceptance'
sys.path.insert(0,str(REFERENCE/'src'))
from mediapi_hand.hand_pipeline import HandPipeline
cv2.setNumThreads(1)
os.sched_setaffinity(0,set(range(8)))
reports=[]
for camera in [1,2]:
 image=ROOT/'testdata'/('mediapi.dual.png' if camera==1 else 'mediapi_2.dual.png')
 stem=f'numeric-cpp{camera}'
 for stale in OUT.glob(stem+'.*.f32'):stale.unlink()
 env=os.environ.copy();env['LD_PRELOAD']=str(ROOT/'build/libhand_ort.so')
 with (OUT/f'probe{camera}.log').open('w') as log:
  child=subprocess.run([str(ROOT/'cpp_app/build/hand_probe'),'--config',str(ROOT/'config.json'),'--image',str(image),'--sequence','--output',str(OUT/(stem+'.json'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=30)
 if child.returncode:raise RuntimeError((OUT/f'probe{camera}.log').read_text())
 actual=json.loads((OUT/(stem+'.json')).read_text())['results']
 spec=json.loads((REFERENCE/'config.json').read_text())['mediapi']
 p=HandPipeline(str(REFERENCE/'models/hand'),backend='spacemit',threads=1,affinity='11',max_hands=2,detection_confidence=.5,presence_confidence=.5,tracking=True,recheck_interval=3,nms_iou=.3,association_iou=.5,cpu_optimization=True,landmark_overlap=True,landmark_batch=True)
 state={'frame':0,'call':0};tensor_checks=[]
 class Capture:
  def __init__(self,model,kind):self.model=model;self.kind=kind
  def __call__(self,tensor):
   name=f"{stem}.frame{state['frame']}.{state['call']}.{self.kind}.f32";state['call']+=1
   found=OUT/name
   if found.exists():
    arr=np.fromfile(found,np.float32).reshape(tensor.shape)
    tensor_checks.append({'frame':state['frame'],'kind':self.kind,'exact':bool(np.array_equal(arr,tensor)),'max_abs':float(np.max(np.abs(arr-tensor)))})
   else:tensor_checks.append({'frame':state['frame'],'kind':self.kind,'missing':True,'exact':False})
   result=self.model(tensor)
   for i,value in enumerate(result):
    np.save(OUT/f"py{camera}.frame{state['frame']}.{state['call']-1}.{self.kind}-out{i}.npy",value)
   if self.kind=="palm":
    np.savez(OUT/f"python-palm{camera}-frame{state['frame']}.npz",raw=result[0],scores=result[1])
   return result
  def close(self):self.model.close()
 for kind,label in [('palm','palm'),('landmark','landmark'),('landmark_batch','batch')]:setattr(p,kind,Capture(getattr(p,kind),label))
 original=cv2.imread(str(image));expected=[];errors=[];maxima={k:0.0 for k in ['points','world','presence','handedness_score','roi']}
 for row in actual:
  state['frame']=row['frame'];state['call']=0
  picture=original.copy()
  if row['scenario']=='blank':picture.fill(80)
  elif row['scenario']=='single':picture[:,picture.shape[1]//2:]=80
  hands,stats=p.process(picture)
  expected.append({'hands':[{k:np.asarray(v).tolist() if isinstance(v,(np.ndarray,tuple)) else v for k,v in h.items()} for h in hands],'palm_runs':stats['palm_runs'],'landmark_runs':stats['landmark_runs']})
  if len(hands)!=len(row['hands']):errors.append(f"frame {row['frame']}: hand count");continue
  if stats['palm_runs']!=row['stats']['palm_runs'] or stats['landmark_runs']!=row['stats']['landmark_runs']:errors.append(f"frame {row['frame']}: model call schedule")
  for a,b in zip(hands,row['hands']):
   if a['label']!=b['label']:errors.append(f"frame {row['frame']}: label")
   for key in maxima:
    difference=float(np.max(np.abs(np.asarray(a[key])-np.asarray(b[key]))));maxima[key]=max(maxima[key],difference)
 p.close()
 (OUT/f'golden-python{camera}.json').write_text(json.dumps(expected,indent=2)+'\n')
 report={'camera':camera,'max_abs':maxima,'errors':errors,'tensors':tensor_checks,'all_tensors_exact':all(r['exact'] for r in tensor_checks)}
 reports.append(report)
 print('CAMERA',camera,'max_abs',maxima,'errors',errors,'tensors_exact',sum(r['exact'] for r in tensor_checks),'/',len(tensor_checks),flush=True)
(OUT/'numeric-comparison.json').write_text(json.dumps(reports,indent=2)+'\n')

assert all(not r["errors"] and r["all_tensors_exact"] and all(v==0 for v in r["max_abs"].values()) for r in reports), "C++/Python differential check failed"
