#!/usr/bin/env python3
"""Development acceptance: cross-check C++ evidence against raw counters."""
import argparse,csv,json,sys
from pathlib import Path
EXPECTED={'yolov8n':[8],'yolov8s':[9,10],'mediapi':[11],'yolov8n_2':[12],'yolov8s_2':[13,14],'mediapi_2':[15]}
def verify(run,minimum_windows=3):
 errors=[];windows=[json.loads(l) for l in (run/'summary-history.jsonl').read_text().splitlines()]
 if len(windows)<minimum_windows:errors.append(f'only {len(windows)} completed windows')
 for i,s in enumerate(windows):
  if s['seconds']<59 or not s['display_enabled']:errors.append(f'window {i+1}: too short or no display')
  if not s['camera_source_owner_verified'] or not s['all_processes_alive']:errors.append(f'window {i+1}: ownership/liveness')
  for n,cpus in EXPECTED.items():
   r=s['results'][n];rows=list(csv.DictReader((run/(n+'.csv')).open()));infer=list(csv.DictReader((run/(n+'.inference.csv')).open()));seq=[int(x['sequence']) for x in rows]
   if any(b<=a for a,b in zip(seq,seq[1:])):errors.append(f'{n}: repeated/reordered input')
   actual={int(x['sequence']):x for x in infer}
   for row in rows:
    original=actual.get(int(row['sequence']))
    if original is None or row['captured_at']!=original['captured_at'] or row['inference_completed_at']!=original['inference_completed_at']:errors.append(f'{n}: display result not paired with its inference');break
   b,e=s['started_monotonic'],s['ended_monotonic']
   display_count=sum(x.get('display_submitted_at') and b<=float(x['display_submitted_at'])<e for x in rows)
   infer_count=sum(b<=float(x['inference_completed_at'])<e for x in infer)
   if display_count!=r['frames'] or infer_count!=r['inferred_frames']:errors.append(f'{n}: window {i+1} count mismatch')
   if r['fps']<20 or r['inference_fps']<20:errors.append(f'{n}: window {i+1} below20FPS')
   if not r['binding_verified'] or r['actual_ep_cpus']!=cpus or r['unexpected_active_threads']:errors.append(f'{n}: wrong EP activity')
   print(f'window {i+1} {n}: display={r["fps"]:.3f} inference={r["inference_fps"]:.3f} EP={r["actual_ep_cpus"]}')
  for payload in s['payload_checks'].values():
   if payload['bgr_std']<1:errors.append('invalid camera payload')
 exit=json.loads((run/'exit.json').read_text())
 if exit['error'] or exit['stuck_workers'] or any(exit['exitcodes'].values()):errors.append('abnormal shutdown')
 report={'passed':not errors,'errors':errors,'windows':len(windows),'run':str(run)}
 (run/'cpp-verification.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,ensure_ascii=False));return 1 if errors else 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--minimum-windows',type=int,default=3);a=p.parse_args();raise SystemExit(verify(a.run,a.minimum_windows))
