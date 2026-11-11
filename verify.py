#!/usr/bin/env python3
"""Audit a recorded live-camera window; optional strict dual-hand coverage."""
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from all_app.acceptance import dual_hand_coverage

def verify(run,require_two_hands=False,min_two_hand_fraction=.9):
    s=json.loads((run/'summary.json').read_text())
    c=json.loads((run/'config.used.json').read_text());errors=[]
    if not s.get('display_enabled'):errors.append('desktop display was disabled')
    if s.get('seconds',0)<59:errors.append('observation shorter than59seconds')
    if not s.get('single_camera_owner_verified'):errors.append('single capture owner not verified')
    if not s.get('all_processes_alive'):errors.append('one or more workers were not alive during observation')
    if c['mediapi']['max_hands']!=2:errors.append('dualhand disabled')
    if s.get('payload_check',{}).get('bgr_std',0)<1:errors.append('payload variation not demonstrated')
    hand_rows=[]
    for name,cores in [('yolov8n',[8]),('yolov8s',[9,10]),('mediapi',[11])]:
        r=s['results'][name]
        if not r['binding_verified'] or r['actual_ep_cpus']!=cores:errors.append(name+' EP mismatch')
        if r.get('unexpected_active_threads'):errors.append(name+' unexpected CPU affinity')
        if r['fps']<20:errors.append(name+' below20FPS')
        with (run/(name+'.csv')).open() as f:rows=[row for row in csv.DictReader(f) if row.get('sequence')]
        seq=[int(row['sequence'])for row in rows]
        if any(b<=a for a,b in zip(seq,seq[1:])):errors.append(name+' sequence order/repeat')
        window=[row for row in rows if row.get('display_submitted_at') and s['started_monotonic']<=float(row['display_submitted_at'])<s['ended_monotonic']]
        if len(window)!=r['frames']:errors.append(name+' raw displayed frame count disagrees with summary')
        if not window:errors.append(name+' no displayed results in observation window')
        if name=='mediapi':hand_rows=window
        print(f"{name}: {r['fps']:.3f} FPS, EP {r['actual_ep_cpus']}")
    coverage=dual_hand_coverage(hand_rows,min_two_hand_fraction)
    print(f"Two-hand coverage: {coverage['two_hand_frames']}/{coverage['total_frames']} ({coverage['two_hand_fraction']:.1%})")
    if require_two_hands and not coverage['passed']:errors.append(f"two-hand coverage below {min_two_hand_fraction:.0%}; live two-hand validation incomplete")
    scope='live two-hand scene' if require_two_hands else 'observed camera scene only'
    print(f'PASS ({scope})' if not errors else 'FAIL: '+'; '.join(errors))
    return errors

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--require-two-hands',action='store_true',help='Require at least90%% of this60second window to show two detected hands')
    p.add_argument('--min-two-hand-fraction',type=float,default=.9)
    args=p.parse_args()
    if not 0<args.min_two_hand_fraction<=1:p.error('min-two-hand-fraction must be in (0,1]')
    return bool(verify(args.run,args.require_two_hands,args.min_two_hand_fraction))
if __name__=='__main__':raise SystemExit(main())
