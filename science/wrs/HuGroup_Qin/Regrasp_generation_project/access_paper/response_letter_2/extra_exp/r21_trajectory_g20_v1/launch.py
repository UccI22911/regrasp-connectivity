"""Idempotent calibration -> reseal -> dual-host preflight -> dispatch gate."""
from .common import *
import json,shlex,shutil,subprocess,sys

def command(args,timeout=1200):
    r=subprocess.run(args,cwd=EXTRA,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
    if r.returncode:raise RuntimeError(str(args[:3])+': '+r.stdout[-3000:])
    return r.stdout

def run():
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR='/tmp/r21_trajectory_mpl',PYTHONUNBUFFERED='1');os.environ.update(env)
    def status(state,**kw):atomic(ROOT/'launch_status.json',dict(utc=utc(),state=state,**kw))
    with lock(ROOT/'launch.lock',False):
        if (ROOT/'launched.json').exists():status('already_launched',**read(ROOT/'launched.json'));return
        status('waiting_for_independent_calibration')
        cal=ROOT/'calibration_repair/cracker_box/calibration.json'
        if not cal.exists():
            live=False
            for d in Path('/proc').iterdir():
                if d.name.isdigit():
                    try:argv=(d/'cmdline').read_bytes().split(b'\0')
                    except OSError:continue
                    if b'r21_trajectory_g20_v1.calibrate_cracker' in argv:live=True;break
            if live:
                while not cal.exists():
                    try:os.kill(int(d.name),0)
                    except ProcessLookupError:break
                    time.sleep(5)
            if not cal.exists():
                with (ROOT/'calibration_repair_service.log').open('a') as log:
                    r=subprocess.run([PYTHON,'-m','r21_trajectory_g20_v1.calibrate_cracker'],cwd=EXTRA,env=env,stdout=log,stderr=subprocess.STDOUT)
                if r.returncode:raise RuntimeError('Calibration repair did not finish; inspect saved records')
        c=read(cal);assert c['valid_queries']>0 and c['beta']>0,'No valid independent calibration; do not invent beta'
        status('freezing_corrected_protocol',cracker_beta=c['beta'],calibration_valid_queries=c['valid_queries'])
        if not (ROOT/'protocol_resealed.json').exists():
            assert not (ROOT/'tasks').exists(),'Cannot reseal after formal work begins'
            arch=ROOT/'preflight_archives/initial_before_calibration_repair';arch.mkdir(parents=True,exist_ok=True)
            for name in ['manifest.json','source','specs','preflight_local.json']:
                f=ROOT/name
                if f.exists():f.rename(arch/name)
            command([PYTHON,'-m','r21_trajectory_g20_v1.prepare'])
            atomic(ROOT/'protocol_resealed.json',dict(manifest_id=read(ROOT/'manifest.json')['id'],reason='Pre-formal Cracker physical-mode calibration repair; no formal results existed',utc=utc()))
        m=validate();status('synchronizing_frozen_inputs',manifest_id=m['id'])
        paths=set(m['inputs'])|set(m['sources'])|{str(ROOT/'manifest.json')};paths|={t['spec'] for t in m['tasks']}
        listing=ROOT/'transfer_files.txt';listing.write_text(''.join(x.lstrip('/')+'\n' for x in sorted(paths)))
        command(['rsync','-rlt','--omit-dir-times','--checksum','--files-from='+str(listing),'/', 'lqin@wrs-a6000:/'])
        status('dual_host_preflight',manifest_id=m['id'])
        command([PYTHON,'-m','r21_trajectory_g20_v1.tests'])
        command([PYTHON,'-m','r21_trajectory_g20_v1.preflight','local'])
        remote='cd '+shlex.quote(str(EXTRA))+' && MPLCONFIGDIR=/tmp/r21_trajectory_mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '+shlex.quote(PYTHON)+' -m r21_trajectory_g20_v1.tests && MPLCONFIGDIR=/tmp/r21_trajectory_mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '+shlex.quote(PYTHON)+' -m r21_trajectory_g20_v1.preflight remote'
        command(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lqin@wrs-a6000',remote])
        command(['rsync','-t','lqin@wrs-a6000:'+str(ROOT/'preflight_remote.json'),str(ROOT/'preflight_remote.json')])
        import numpy as np
        a,b=[read(ROOT/f'preflight_{h}.json') for h in ('local','remote')];assert a['manifest_id']==b['manifest_id']==m['id']
        assert a['endpoints']==b['endpoints'],'Physical endpoint classification differs across hosts'
        for obj in m['config']['objects']:
            for key in ('Q','J_seq','R','J_lambda','grad_J_seq','grad_J_lambda'):
                np.testing.assert_allclose(a['objects'][obj]['scores'][key],b['objects'][obj]['scores'][key],rtol=1e-3,atol=1e-3)
        atomic(ROOT/'dual_host_audit.json',dict(passed=True,manifest_id=m['id'],objects=8,endpoint_queries=40,independent_calibration_sha256=digest(cal),source_input_sha_verified=True,utc=utc()))
        units={}
        for host in ('local','remote'):
            unit=f'r21-trajectory-g20-{host}-v1-20261119';cpus='2-23' if host=='local' else '1-19'
            args=['systemd-run','--user','--unit='+unit,'--collect','--property=Restart=no','--property=CPUAffinity='+cpus,'--working-directory='+str(EXTRA),'--setenv=MPLCONFIGDIR=/tmp/r21_trajectory_mpl','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',PYTHON,'-u','-m','r21_trajectory_g20_v1.dispatch',host]
            command(args if host=='local' else ['ssh','lqin@wrs-a6000',shlex.join(args)])
            units[host]=unit
        unit='r21-trajectory-g20-pull-v1-20261119'
        command(['systemd-run','--user','--unit='+unit,'--collect','--property=Restart=no','--property=CPUAffinity=2-23','--working-directory='+str(EXTRA),PYTHON,'-u','-m','r21_trajectory_g20_v1.monitor'])
        units['pull']=unit;atomic(ROOT/'launched.json',dict(manifest_id=m['id'],units=units,utc=utc(),registered_queries=40,grasp_count=20));status('running',manifest_id=m['id'],units=units)
if __name__=='__main__':
    try:run()
    except Exception as e:
        atomic(ROOT/'launch_status.json',dict(utc=utc(),state='attention_required',error=repr(e)));raise
