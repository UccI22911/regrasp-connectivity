from .common import *
import subprocess,shlex

def cmd(args,timeout=1200):
    r=subprocess.run(args,cwd=EXTRA,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
    if r.returncode:raise RuntimeError(str(args[:3])+': '+r.stdout[-1800:])
    return r.stdout

def run():
    with lock(ROOT/'coordinate.lock',False):
        m=validate();paths=set(m['inputs'])|set(m['sources'])|{str(ROOT/'manifest.json')};paths.update(t['spec'] for t in m['tasks']);listing=ROOT/'transfer_files.txt';listing.write_text(''.join(x.lstrip('/')+'\n' for x in sorted(paths)))
        cmd(['rsync','-rlt','--omit-dir-times','--checksum','--files-from='+str(listing),'/', 'lqin@wrs-a6000:/'])
        def state(name,**kw):atomic(ROOT/'coordinate_status.json',dict(manifest_id=m['id'],utc=utc(),state=name,**kw))
        from .combined import summarize
        while True:
            summarize();state('waiting_for_original40',original_complete=read(BASE/'summary.json')['complete_queries'])
            completion=BASE/'completion.json'
            if completion.exists():
                c=read(completion);assert c['final_audit_pass'] and c['manifest_id']==m['registration_extension']['base_manifest_id'] and c['summary_sha256']==digest(BASE/'summary.json');break
            time.sleep(30)
        # A committed completion is necessary; real host dispatch/process state is
        # also checked before taking the same reserved CPU/GPU slots.
        for host in ('local','remote'):
            if host=='local':s=read(BASE/f'dispatch_{host}/status.json')
            else:s=json.loads(cmd(['ssh','lqin@wrs-a6000','cat '+str(BASE/f'dispatch_{host}/status.json')],30))
            assert s['state']=='complete' and not s['active'],'Previous workers still active'
        state('extension_dual_host_preflight')
        cmd([PYTHON,'-m','r21_trajectory_g20_n10_extension_v1.tests'])
        cmd([PYTHON,'-m','r21_trajectory_g20_n10_extension_v1.preflight','local'])
        remote='cd '+shlex.quote(str(EXTRA))+' && MPLCONFIGDIR=/tmp/r21_trajectory_mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '+shlex.quote(PYTHON)+' -m r21_trajectory_g20_n10_extension_v1.tests && MPLCONFIGDIR=/tmp/r21_trajectory_mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '+shlex.quote(PYTHON)+' -m r21_trajectory_g20_n10_extension_v1.preflight remote'
        cmd(['ssh','lqin@wrs-a6000',remote]);cmd(['rsync','-t','lqin@wrs-a6000:'+str(ROOT/'preflight_remote.json'),str(ROOT/'preflight_remote.json')])
        import numpy as np
        a,b=[read(ROOT/f'preflight_{h}.json') for h in ('local','remote')];assert a['endpoints']==b['endpoints']
        for obj in m['config']['objects']:
            for k in ('Q','J_seq','R','J_lambda','grad_J_seq','grad_J_lambda'):np.testing.assert_allclose(a['objects'][obj]['scores'][k],b['objects'][obj]['scores'][k],rtol=1e-3,atol=1e-3)
        atomic(ROOT/'dual_host_audit.json',dict(manifest_id=m['id'],passed=True,objects=8,queries=40,utc=utc()))
        for host in ('local','remote'):
            args=['systemd-run','--user','--unit=r21-trajectory-g20-n10-'+host+'-20261119','--collect','--property=Restart=no','--property=CPUAffinity='+('2-23' if host=='local' else '1-19'),'--working-directory='+str(EXTRA),'--setenv=MPLCONFIGDIR=/tmp/r21_trajectory_mpl','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=OMP_NUM_THREADS=1',PYTHON,'-u','-m','r21_trajectory_g20_n10_extension_v1.dispatch',host]
            cmd(args if host=='local' else ['ssh','lqin@wrs-a6000',shlex.join(args)])
        cmd(['systemd-run','--user','--unit=r21-trajectory-g20-n10-pull-20261119','--collect','--property=Restart=no','--property=CPUAffinity=2-23','--working-directory='+str(EXTRA),PYTHON,'-u','-m','r21_trajectory_g20_n10_extension_v1.monitor'])
        while True:
            s=summarize();state('extension_running',combined_complete=s['complete_queries'])
            if (ROOT/'completion.json').exists() and s['complete_queries']==80:
                summarize(final=True);state('analysis_complete',combined_complete=80);return
            time.sleep(60)
if __name__=='__main__':
    import json
    try:run()
    except Exception as e:atomic(ROOT/'coordinate_status.json',dict(utc=utc(),state='attention_required',error=repr(e)));raise
