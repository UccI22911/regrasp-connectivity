from .common import *
from r21_trajectory_g20_v1.preflight import preflight
if __name__=='__main__':
    import sys
    preflight(sys.argv[1])
