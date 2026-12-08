#!/usr/bin/env python3
"""Download pinned release assets, verify SHA256 and optionally extract into an independent workspace."""
from pathlib import Path
import argparse,hashlib,json,tarfile,urllib.request,os
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def extract(p,d):
 d=d.resolve()
 with tarfile.open(p,'r:gz') as t:
  for m in t:
   target=(d/m.name).resolve()
   if not target.is_relative_to(d):raise ValueError('Unsafe archive member')
   if m.isdir():target.mkdir(parents=True,exist_ok=True)
   elif m.isfile():
    target.parent.mkdir(parents=True,exist_ok=True)
    with t.extractfile(m) as src,target.open('wb') as out:
     while b:=src.read(1<<20):out.write(b)
    target.chmod(m.mode & 0o777)
   elif m.issym():
    if not (target.parent/m.linkname).resolve().is_relative_to(d):raise ValueError('Unsafe link')
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():target.symlink_to(m.linkname)
   else:raise ValueError('Unsupported archive member '+m.name)
def main():
 q=argparse.ArgumentParser();q.add_argument('--workspace',type=Path,required=True);q.add_argument('--asset',action='append',help='filename; repeat for selected assets, default inputs+runtime');q.add_argument('--all',action='store_true');q.add_argument('--download-only',action='store_true');a=q.parse_args()
 m=json.loads((ROOT/'provenance/release_assets.json').read_text());wanted=a.asset or ['inputs-models-v1.tar.gz','wrs-runtime-v1.tar.gz'];dest=a.workspace.resolve();dest.mkdir(parents=True,exist_ok=True);cache=dest/'downloads';cache.mkdir(exist_ok=True)
 for r in m['assets']:
  if not a.all and r['name'] not in wanted:continue
  p=cache/r['name']
  if not p.exists() or sha(p)!=r['sha256']:
   url=f"https://github.com/{m['repository']}/releases/download/{m['tag']}/{r['name']}";print('Downloading',r['name'],flush=True);tmp=p.with_suffix('.part');urllib.request.urlretrieve(url,tmp)
   if sha(tmp)!=r['sha256']:raise RuntimeError('SHA256 mismatch: '+r['name'])
   tmp.replace(p)
  if not a.download_only:extract(p,dest)
  print('Verified',r['name'],flush=True)
if __name__=='__main__':main()
