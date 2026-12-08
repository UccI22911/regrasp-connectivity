#!/usr/bin/env python3
"""Fresh eight-object CUDA/physical preflight plus all-query screening."""
from pathlib import Path
import sys
from unittest.mock import patch

import validate_r21_direct_v3 as validation
import run_r21_allmode_g20_direct_v4 as V4
from r21_fixed_endpoint_screen import screen_all


def main():
    root = Path(sys.argv[sys.argv.index('--root')+1]).resolve()
    V4.freeze(root)
    report = screen_all(root)
    print('ENDPOINT_SCREENING', report['endpoint_valid_queries'], '/', report['registered_queries'], flush=True)
    with patch.object(validation.V3, 'freeze', V4.freeze), \
         patch.object(validation.V3, 'VERSION', V4.VERSION):
        validation.main()
    V4.checked_preflight(root)


if __name__ == '__main__':
    main()
