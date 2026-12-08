#!/usr/bin/env python3
"""Independent memory watchdog controlling only this experiment's worker units."""
from __future__ import annotations
import argparse
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from analyze_r21_shared_counts import analyze as shared_counts, dump

HERE=Path(__file__).resolve().parent
GIB=1024**3


def available_bytes(path=Path('/proc/meminfo')):
    for line in path.read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable is unavailable; refusing to guess free memory')


def memory_decision(available,running,low,resume):
    if running and available<low:
        return 'kill'
    if not running:
        return 'resume' if available>=resume else 'wait'
    return 'continue'


def load_json(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def progress_key(root,expected_pid=None):
    p=load_json(root/'resource_worker_progress.json',{})
    record=load_json(root/'job_status.json',{})
    job=record.get('current') or {}
    # A new worker may still be loading while the previous worker's pair marker
    # remains on disk. Never count that as a failure of the stale planning pair.
    if expected_pid and str(expected_pid)!='0' and str(p.get('pid'))!=str(expected_pid):
        return json.dumps(dict(phase='worker_startup',current=job),sort_keys=True)
    if p.get('phase')=='planning':
        stage=p.get('stage',job.get('stage','unknown'))
        condition=p.get('condition',job.get('condition')) if stage=='cell' else None
        arm=p.get('arm',job.get('arm')) if stage=='cell' else None
        return '/'.join(str(v) for v in [p.get('object'),p.get('pair_id'),stage,
            condition,arm,p.get('candidate'),p.get('step'),p.get('g1'),p.get('g2')])
    return json.dumps(job,sort_keys=True)


def migrate_retry_keys(state):
    if state.get('checkpoint_key_schema',1)<2:
        # Old keys omit condition/arm and cannot safely be assigned to one cell.
        state.setdefault('legacy_memory_interruptions',{}).update(state.get('memory_interruptions',{}))
        state['memory_interruptions']={}
        state['checkpoint_key_schema']=2


def unit_state(unit):
    if not unit:
        return dict(ActiveState='inactive',Result='none')
    result=subprocess.run(['systemctl','--user','show',unit,'--property=ActiveState',
        '--property=SubState','--property=Result',
        '--property=MainPID'],capture_output=True,text=True,check=False)
    return dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)


def main(args):
    root=args.root.resolve()
    worker_script=Path(getattr(args,'worker_script',None) or HERE/'resume_r21_resource_guarded.py').resolve()
    worker_prefix=getattr(args,'worker_prefix',None) or 'r21-g20-v2-worker-20261115'
    assert worker_script.is_file()
    assert worker_prefix.replace('-','').isalnum(), 'Invalid dedicated worker unit prefix'
    cfg=dict(low_available_gib=args.low_gib,resume_available_gib=args.resume_gib,
        monitor='system_MemAvailable_only',
        poll_seconds=args.interval,resume_stable_seconds=10,same_checkpoint_retries=3,
        checkpoint_key_schema=2,
        worker_script=str(worker_script),worker_prefix=worker_prefix,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    assert 0<args.low_gib<args.resume_gib
    assert load_json(root/'headless_equivalence_validation.json',{}).get('passed'), 'Headless equivalence check required'
    config=load_json(root/'config.json')
    from r21_native_memory import validate_frozen_sources
    validate_frozen_sources(root,config)
    lock=(root/'memory_watchdog.lock').open('w')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    dump(root/'memory_watchdog_config.json',cfg)
    state=load_json(root/'memory_watchdog_status.json',{})
    state.update(state='running',stage='starting',policy=cfg)
    state.pop('worker_memory_gib',None)
    state.setdefault('starts',0)
    state.setdefault('memory_interruptions',{})
    migrate_retry_keys(state)
    unit=state.get('worker_unit')
    last_analysis=0.
    stable_since=None
    handled=bool(state.get('pending_resource_retry'))
    def save():
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        dump(root/'memory_watchdog_status.json',state)
    def event(kind,**extra):
        with (root/'memory_watchdog_events.jsonl').open('a') as out:
            out.write(json.dumps(dict(event=kind,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra))+'\n')
    def interrupted(reason):
        key=progress_key(root,expected_pid=state.get('worker_service',{}).get('MainPID'))
        count=state['memory_interruptions'].get(key,0)+1
        state['memory_interruptions'][key]=count
        state.update(last_interrupted_checkpoint=key,last_interrupt_reason=reason,pending_resource_retry=True)
        job=load_json(root/'job_status.json',{})
        job.update(state='interrupted',resource_reason=reason)
        dump(root/'job_status.json',job)
        event('memory_interruption',checkpoint=key,retries=count,reason=reason,
              checkpoint_key_schema=2,job=load_json(root/'job_status.json',{}).get('current'),
              progress=load_json(root/'resource_worker_progress.json',{}))
        if count>=3:
            state.update(state='needs_attention',stage='repeated_memory_failure')
            save()
            return False
        return True
    save()
    try:
        while True:
            snapshot=unit_state(unit)
            active=snapshot.get('ActiveState') in ('active','activating','deactivating')
            available=available_bytes()
            state.update(available_gib=round(available/GIB,3),
                         worker_unit=unit,worker_service=snapshot,
                         progress=load_json(root/'resource_worker_progress.json',{}))
            if active:
                handled=False
                stable_since=None
                if memory_decision(available,True,args.low_gib*GIB,args.resume_gib*GIB)=='kill':
                    state['stage']='terminating_for_memory';save()
                    event('kill',unit=unit,available=available)
                    # A dedicated cgroup ensures no unrelated process is targeted.
                    subprocess.run(['systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',unit],check=True)
                    subprocess.run(['systemctl','--user','stop',unit],check=False,timeout=10)
                    handled=True
                    if not interrupted('memory_guard'):break
                    state['stage']='waiting_for_memory'
                else:
                    state['stage']='running'
            else:
                job=load_json(root/'job_status.json',{})
                if job.get('state')=='complete':
                    state.update(state='complete',stage='complete');save()
                    shared_counts(root)
                    break
                if unit and not handled:
                    result=snapshot.get('Result')
                    if result=='oom-kill':
                        if not interrupted('cgroup_or_system_oom'):break
                    else:
                        state.update(state='needs_attention',stage='worker_failure',failure=snapshot)
                        event('worker_failure',service=snapshot);save();break
                    handled=True
                if available>=args.resume_gib*GIB:
                    stable_since=time.monotonic() if stable_since is None else stable_since
                    state['stage']='memory_recovery_cooldown'
                    if time.monotonic()-stable_since>=10:
                        state['starts']+=1
                        unit=f"{worker_prefix}-{state['starts']:04d}.service"
                        cmd=['systemd-run','--user','--unit='+unit,
                            '--property=WorkingDirectory='+str(HERE),
                            '--property=TimeoutStopSec=5s','--property=KillMode=control-group',
                            '--property=StandardOutput=append:'+str(root/'driver.log'),
                            '--property=StandardError=append:'+str(root/'driver.log'),
                            '--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
                            '--setenv=OPENBLAS_NUM_THREADS=1','--setenv=BLIS_NUM_THREADS=1',
                            '--setenv=NUMEXPR_NUM_THREADS=1',
                            '--setenv=MPLCONFIGDIR=/tmp/r21_mpl',sys.executable,'-u',
                            str(worker_script),'--root',str(root),'--stage','run']
                        subprocess.run(cmd,check=True)
                        state.update(worker_unit=unit,stage='resuming')
                        state['pending_resource_retry']=False
                        event('resume',unit=unit,checkpoint=progress_key(root))
                        stable_since=None
                        handled=False
                else:
                    stable_since=None
                    state['stage']='waiting_for_memory'
            save()
            if time.monotonic()-last_analysis>=60:
                shared_counts(root)
                last_analysis=time.monotonic()
            time.sleep(args.interval)
    except BaseException as exc:
        state.update(state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
        raise
    finally:
        save()
        lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--low-gib',type=float,default=8.)
    parser.add_argument('--resume-gib',type=float,default=12.)
    parser.add_argument('--interval',type=float,default=2.)
    parser.add_argument('--worker-script',type=Path)
    parser.add_argument('--worker-prefix')
    main(parser.parse_args())
