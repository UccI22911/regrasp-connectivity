from .common import *
import subprocess

def command(args,timeout=600):
    r=subprocess.run(args,cwd=EXTRA,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
    if r.returncode:raise RuntimeError('command failed '+str(args[:2])+': '+r.stdout[-2000:])
    return r.stdout

def run():
    m=validate(full=False)
    with lock(ROOT/'monitor.lock',False):
        while True:
            try:
                command(['rsync','-a','lqin@wrs-a6000:'+str(ROOT/'dispatch_remote')+'/',str(ROOT/'dispatch_remote')+'/'],180)
                for t in m['tasks']:
                    if t['host']!='remote' or ready(t,m):continue
                    # No unfinished remote query is counted; transfer atomic commits last
                    # and audit every durable artifact before publishing locally.
                    remote='lqin@wrs-a6000:'+str(ROOT/'tasks'/t['id'])+'/'
                    stage=ROOT/'incoming'/t['id'];stage.mkdir(parents=True,exist_ok=True)
                    flag=command(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lqin@wrs-a6000','test -f '+str(ROOT/'tasks'/t['id']/'complete.json')+' && echo ready || true'],30)
                    if 'ready' not in flag:continue
                    command(['rsync','-a',remote,str(stage)+'/'],600)
                    c=read(stage/'complete.json');assert c['manifest_id']==m['id'] and c['result_sha256']==digest(stage/'result.json') and c['artifact_sha256']==digest(stage/'artifact_hashes.json')
                    for f,h in read(stage/'artifact_hashes.json')['files'].items():assert digest(stage/f)==h,(t['id'],f)
                    dst=ROOT/'tasks'/t['id'];dst.parent.mkdir(exist_ok=True)
                    if dst.exists():raise RuntimeError('Unexpected duplicate query directory '+str(dst))
                    stage.rename(dst)
                from .summary import summarize
                s=summarize();atomic(ROOT/'remote_pull_status.json',dict(manifest_id=m['id'],utc=utc(),state='running',complete=s['complete_queries']))
                if s['complete_queries']==40:
                    s=summarize(final=True);atomic(ROOT/'remote_pull_status.json',dict(manifest_id=m['id'],utc=utc(),state='analysis_complete',complete=40,final_audit_pass=s['final_audit_pass']));return
            except Exception as e:
                append(ROOT/'monitor_events.jsonl',dict(utc=utc(),error=repr(e)));atomic(ROOT/'remote_pull_status.json',dict(manifest_id=m['id'],utc=utc(),state='retrying',error=repr(e)))
            time.sleep(60)
if __name__=='__main__':run()
