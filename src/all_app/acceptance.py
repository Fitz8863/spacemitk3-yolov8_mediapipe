"""Evidence checks shared by runtime summaries and offline acceptance."""
def cpu_set(mask):
    cpus=set()
    for part in mask.strip().split(','):
        if not part:raise ValueError('Empty CPU mask')
        if '-' in part:
            first,last=map(int,part.split('-',1))
            if first>last:raise ValueError('Reversed CPU range')
            cpus.update(range(first,last+1))
        else:cpus.add(int(part))
    return cpus


def ep_activity(before,after,requested):
    active=[];invalid=[];observed=set()
    for tid,last in after.items():
        first=before.get(tid)
        new=first is None or first.get('starttime')!=last.get('starttime')
        delta=last['ticks'] if new else last['ticks']-first['ticks']
        if delta<=0:continue
        allowed=cpu_set(last['allowed'])
        if allowed and allowed.issubset(range(8)):continue
        row={'tid':int(tid),**last,'delta_ticks':delta,'new_during_window':new}
        active.append(row)
        # Caller/UI threads must stay on X100; EP workers must expose a single
        # selected A100 CPU. A broad mask cannot prove which EP CPU executed.
        if len(allowed)!=1 or not allowed.issubset(requested):invalid.append(row)
        elif next(iter(allowed))>=8:observed.update(allowed)
    return {'actual_ep_cpus':sorted(observed),'active_ep_threads':active,
            'unexpected_active_threads':invalid,
            'binding_verified':not invalid and sorted(observed)==sorted(requested)}


def dual_hand_coverage(rows,required_fraction=.9):
    if not 0<required_fraction<=1:raise ValueError('required_fraction must be in (0,1]')
    count=sum(int(row['objects'])==2 for row in rows)
    fraction=count/len(rows) if rows else 0.
    return {'two_hand_frames':count,'total_frames':len(rows),
            'two_hand_fraction':fraction,'required_fraction':required_fraction,
            'passed':bool(rows) and fraction>=required_fraction}
