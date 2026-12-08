from .common import *
from r21_trajectory_g20_v1.worker import run
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('host',choices=HOSTS);p.add_argument('task');a=p.parse_args()
    try:run(a.host,a.task)
    except ResourceStop as e:print('RESOURCE_PROTECTION',e,flush=True);raise SystemExit(75)
