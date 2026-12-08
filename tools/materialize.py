#!/usr/bin/env python3
"""Create a portable working copy; never edits frozen sources or manifests in this repository."""
from pathlib import Path
import argparse,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
PREFIXES=['/home/lqin/Desktop/2nd_paper_access/wrs','/home/lqin/Desktop/qinl/wrs','/home/lqin/Desktop/wrs']
def main():
 q=argparse.ArgumentParser();q.add_argument('--workspace',type=Path,required=True);a=q.parse_args();d=a.workspace.resolve()
 if ROOT==d or ROOT.is_relative_to(d) or d.is_relative_to(ROOT):raise ValueError('Use an independent workspace outside the repository')
 if (d/'portable_paths.json').exists():raise ValueError('Already materialized. Use a new workspace to avoid rewriting a running experiment.')
 shutil.copytree(ROOT/'science',d,dirs_exist_ok=True);changes=[]
 for p in d.rglob('*.py'):
  if 'downloads' in p.parts:continue
  text=p.read_text();new=text
  for old in PREFIXES:new=new.replace(old,str(d))
  if new!=text:
   p.write_text(new);changes.append(dict(file=str(p.relative_to(d)),original_sha256=hashlib.sha256(text.encode()).hexdigest(),portable_sha256=hashlib.sha256(new.encode()).hexdigest()))
 (d/'portable_paths.json').write_text(json.dumps(dict(scope='absolute path prefixes only; objectives, updates and checks unchanged',changes=changes),indent=2)+'\n')
 print('Portable workspace',d,'path-adapted files',len(changes))
if __name__=='__main__':main()
