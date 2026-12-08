from .common import *
import argparse
install()
from r21_trajectory_g20_v1.worker import run

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('host',choices=('local','remote'));p.add_argument('task');a=p.parse_args()
    try:run(a.host,a.task)
    except C.ResourceStop as e:print('RESOURCE_PROTECTION',str(e),flush=True);raise SystemExit(75)
