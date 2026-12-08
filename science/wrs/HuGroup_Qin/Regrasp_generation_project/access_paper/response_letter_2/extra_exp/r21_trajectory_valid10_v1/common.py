from pathlib import Path
from r21_trajectory_g20_v1 import common as C
from r21_trajectory_dispatch_v2_20261119 import shared

EXTRA=C.EXTRA
BASE=C.ROOT
EXT=EXTRA/'results/r21_trajectory_g20_n10_extension_20261119_v1'
PRIOR=EXTRA/'results/r21_trajectory_g20_n10_20261119'
ROOT=EXTRA/'results/r21_trajectory_valid10_20261120_v1'
read,atomic,digest,identity,utc=C.read,C.atomic,C.digest,C.identity,C.utc

def install():
    C.ROOT=ROOT
    C.gpu_lease=shared.shared_gpu_lease

