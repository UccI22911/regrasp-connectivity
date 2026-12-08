from .common import *
import subprocess
def main():
 with lock(ROOT/'local_pull.lock',False):
  while True:
   try:
    subprocess.run(['rsync','-a','--exclude=*.tmp*','--exclude=*.lock','--exclude=source_snapshots/','lqin@wrs-a6000:'+str(ROOT)+'/',str(ROOT)+'/'],check=True,timeout=300,stdout=subprocess.DEVNULL)
    m=validate();s=read(ROOT/'summary.json') if (ROOT/'summary.json').exists() else None
    atomic(ROOT/'remote_pull_status.json',dict(ok=True,utc=utc(),manifest_id=m['id'],summary=s and s['completed_queries']))
    if (ROOT/'completion.json').exists():
     from .summary import summarize
     remote=read(ROOT/'completion.json');assert remote['final_audit_pass'] and remote['summary_sha256']==digest(ROOT/'summary.json')
     # Audit every received path once, preserving the remote final summary identity.
     for t in m['tasks']:
      assert ready(t,m);p=ROOT/'tasks'/t['id'];assert read(p/'complete.json')['artifact_sha256']==digest(p/'artifact_hashes.json')
      for name,h in read(p/'artifact_hashes.json')['files'].items():assert digest(p/name)==h,(t['id'],name)
     for name in ['analysis','decision']:assert remote[name+'_sha256']==digest(ROOT/(name+'.json'))
     atomic(ROOT/'local_receive_audit.json',dict(manifest_id=m['id'],remote_completion_sha256=digest(ROOT/'completion.json'),all_5443_task_paths_sha_pass=True,utc=utc()));return
   except Exception as e:atomic(ROOT/'remote_pull_status.json',dict(ok=False,error=repr(e),utc=utc()))
   time.sleep(60)
if __name__=='__main__':main()
