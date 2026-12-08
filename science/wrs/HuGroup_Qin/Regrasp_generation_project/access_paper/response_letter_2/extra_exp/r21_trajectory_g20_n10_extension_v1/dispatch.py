from .common import *
import argparse,subprocess,sys,signal

_previous_cpu=None
def resource():
    global _previous_cpu
    lines=Path("/proc/stat").read_text().splitlines();now={}
    for line in lines:
        key,*values=line.split()
        if key.startswith("cpu"):
            v=list(map(int,values));now[key]=(sum(v[:8]),v[3]+v[4])
    usage={}
    if _previous_cpu:
        for key,(total,idle) in now.items():
            dt=total-_previous_cpu[key][0];di=idle-_previous_cpu[key][1]
            usage[key]=None if dt<=0 else 100*(dt-di)/dt
    _previous_cpu=now
    out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()[0].split(',')
    return dict(mem_available_mib=available_mib(),gpu_free_mib=int(out[0]),gpu_util_percent=int(out[1]),loadavg=list(os.getloadavg()),cpu_percent=usage)

def run(host):
    m=validate(host);cfg=HOSTS[host];folder=ROOT/f'dispatch_{host}';folder.mkdir(exist_ok=True)
    gate=read(ROOT/f'preflight_{host}.json');assert gate['passed'] and gate['manifest_id']==m['id']
    tasks=[t for t in m['tasks'] if t['host']==host];live={};failures={};protections=0
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR='/tmp/r21_trajectory_mpl',PYTHONUNBUFFERED='1')
    with lock(folder/'dispatch.lock',False):
        while True:
            for tid,(proc,cpu,log) in list(live.items()):
                code=proc.poll()
                if code is None:continue
                log.close();del live[tid]
                append(folder/'events.jsonl',dict(utc=utc(),event='worker_exit',task=tid,pid=proc.pid,code=code))
                if code==75:protections+=1
                elif code!=0:failures[tid]=failures.get(tid,0)+1
            done=[t['id'] for t in tasks if ready(t,m)]
            res=resource();pending=[t for t in tasks if t['id'] not in done and t['id'] not in live and failures.get(t['id'],0)<2]
            # Startup reservation counts memory not yet allocated by new children.
            used={v[1] for v in live.values()};admit=(len(live)<cfg['workers'] and pending and res['mem_available_mib']>cfg['reserve_ram_mib']+3072 and res['gpu_free_mib']>cfg['reserve_gpu_mib']+1200)
            if admit:
                t=pending[0];cpu=next(x for x in cfg['cpus'] if x not in used);log=(folder/(t['id']+'.log')).open('a')
                cmd=['taskset','-c',str(cpu),PYTHON,'-m','r21_trajectory_g20_n10_extension_v1.worker',host,t['id']]
                proc=subprocess.Popen(cmd,cwd=EXTRA,env=env,stdout=log,stderr=subprocess.STDOUT)
                live[t['id']]=(proc,cpu,log);append(folder/'events.jsonl',dict(utc=utc(),event='worker_start',task=t['id'],pid=proc.pid,cpu=cpu))
            rows=[]
            for tid,(proc,cpu,_) in live.items():
                f=Path('/proc')/str(proc.pid)/'status';rss=0
                if f.exists():rss=next((int(x.split()[1]) for x in f.read_text().splitlines() if x.startswith('VmRSS:')),0)
                rows.append(dict(task=tid,pid=proc.pid,cpu=cpu,rss_kib=rss,progress=read(ROOT/'tasks'/tid/'progress.json') if (ROOT/'tasks'/tid/'progress.json').exists() else {}))
            state='complete' if len(done)==len(tasks) else 'attention_required' if not live and not pending else 'running'
            status=dict(manifest_id=m['id'],host=socket.gethostname(),utc=utc(),state=state,limits=cfg,total=len(tasks),complete=len(done),active=rows,failures=failures,protection_interruptions=protections,resources=res)
            atomic(folder/'status.json',status);append(folder/'resource_samples.jsonl',status)
            if state in ('complete','attention_required'):return
            time.sleep(12)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('host',choices=HOSTS);a=p.parse_args();run(a.host)
