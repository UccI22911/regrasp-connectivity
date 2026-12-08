from .common import *
install()
import subprocess,time
from .summary import summarize

def command(args,timeout=600):
    r=subprocess.run(args,cwd=EXTRA,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
    if r.returncode:raise RuntimeError(str(args[:3])+': '+r.stdout[-2000:])
    return r.stdout

def run():
    m=read(ROOT/'manifest.json')
    with C.lock(ROOT/'monitor.lock',False):
        while True:
            try:
                command(['rsync','-a','lqin@wrs-a6000:'+str(ROOT/'dispatch_remote')+'/',str(ROOT/'dispatch_remote')+'/'],180)
                for t in m['tasks']:
                    if t['host']!='remote' or C.ready(t,m):continue
                    remote='lqin@wrs-a6000:'+str(ROOT/'tasks'/t['id'])+'/'
                    flag=command(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lqin@wrs-a6000','test -f '+str(ROOT/'tasks'/t['id']/'complete.json')+' && echo ready || true'],30)
                    if 'ready' not in flag:continue
                    stage=ROOT/'incoming'/t['id'];stage.mkdir(parents=True,exist_ok=True);command(['rsync','-a',remote,str(stage)+'/'],600)
                    c=read(stage/'complete.json');assert c['manifest_id']==m['id'] and c['result_sha256']==digest(stage/'result.json') and c['artifact_sha256']==digest(stage/'artifact_hashes.json')
                    for f,h in read(stage/'artifact_hashes.json')['files'].items():assert digest(stage/f)==h,(t['id'],f)
                    dst=ROOT/'tasks'/t['id'];dst.parent.mkdir(parents=True,exist_ok=True)
                    if dst.exists():raise RuntimeError('Unexpected duplicate '+str(dst))
                    stage.rename(dst)
                s=summarize();atomic(ROOT/'monitor_status.json',dict(manifest_id=m['id'],utc=utc(),state='running',complete=s['complete_queries'],eligible=s['eligible_complete_queries']))
                if s['complete_queries']==104:
                    s=summarize(final=True);atomic(ROOT/'monitor_status.json',dict(manifest_id=m['id'],utc=utc(),state='analysis_complete',complete=104,final_audit_pass=s['final_audit_pass']));return
            except Exception as e:
                C.append(ROOT/'monitor_events.jsonl',dict(utc=utc(),error=repr(e)));atomic(ROOT/'monitor_status.json',dict(manifest_id=m['id'],utc=utc(),state='retrying',error=repr(e)))
            time.sleep(60)
if __name__=='__main__':run()
