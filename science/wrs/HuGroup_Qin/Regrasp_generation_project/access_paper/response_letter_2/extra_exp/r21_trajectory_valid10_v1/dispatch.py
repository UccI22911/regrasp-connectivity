from .common import *
install()
import argparse,os,socket,subprocess,time
from r21_trajectory_g20_v1.dispatch import resource

def run(host):
    m=C.validate(host);cfg=shared.HOSTS[host];folder=ROOT/f'dispatch_{host}';folder.mkdir(exist_ok=True)
    gate=read(ROOT/f'preflight_{host}.json');assert gate['passed'] and gate['manifest_id']==m['id']
    assert read(ROOT/'dual_host_audit.json')['passed']
    tasks=[t for t in m['tasks'] if t['host']==host];live={};failures={};protections=0
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR='/tmp/r21_trajectory_mpl',PYTHONUNBUFFERED='1')
    with C.lock(folder/'dispatch.lock',False):
        while True:
            for tid,(proc,cpu,log) in list(live.items()):
                code=proc.poll()
                if code is None:continue
                log.close();del live[tid];C.append(folder/'events.jsonl',dict(utc=utc(),event='worker_exit',task=tid,pid=proc.pid,code=code))
                if code==75:protections+=1
                elif code!=0:failures[tid]=failures.get(tid,0)+1
            done=[t['id'] for t in tasks if C.ready(t,m)];res=resource()
            pending=[t for t in tasks if t['id'] not in done and t['id'] not in live and failures.get(t['id'],0)<2]
            used={v[1] for v in live.values()};cpus=[c for c in cfg['cpus'] if c not in used]
            if cpus and pending and len(live)<cfg['workers'] and res['mem_available_mib']>cfg['reserve_ram_mib']+3072 and res['gpu_free_mib']>cfg['reserve_gpu_mib']+1400:
                t=pending[0];cpu=cpus[0];log=(folder/(t['id']+'.log')).open('a')
                proc=subprocess.Popen(['taskset','-c',str(cpu),C.PYTHON,'-m','r21_trajectory_valid10_v1.worker',host,t['id']],cwd=EXTRA,env=env,stdout=log,stderr=subprocess.STDOUT)
                live[t['id']]=(proc,cpu,log);C.append(folder/'events.jsonl',dict(utc=utc(),event='worker_start',task=t['id'],pid=proc.pid,cpu=cpu))
            active=[dict(task=tid,pid=proc.pid,cpu=cpu,progress=read(ROOT/'tasks'/tid/'progress.json') if (ROOT/'tasks'/tid/'progress.json').exists() else {}) for tid,(proc,cpu,_) in live.items()]
            state='complete' if len(done)==len(tasks) else 'attention_required' if not live and not pending else 'running'
            status=dict(manifest_id=m['id'],host=socket.gethostname(),utc=utc(),state=state,limits=cfg,total=len(tasks),complete=len(done),active=active,failures=failures,protection_interruptions=protections,resources=res)
            atomic(folder/'status.json',status);C.append(folder/'resource_samples.jsonl',status)
            if state in ('complete','attention_required'):return
            time.sleep(12)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('host',choices=('local','remote'));run(p.parse_args().host)
