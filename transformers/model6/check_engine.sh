#!/bin/bash
# Pin the engine build inputs. The CUDA adapter has its own version per policy.
set -euo pipefail
export LC_ALL=C
cd /sim
digest=$(sha256sum Makefile config.yaml scripts/*.py src/{engine,game,renderer,server,tests,tools}/* third_party/*.[ch] | sha256sum)
if [[ ${digest%% *} != dbadab318369a6e404874339d404947c584a30a451ce8a60e68eaf16df50bb4d ]]; then
    echo "Unexpected cs2.c sources. Check the simulator revision pinned in README.md." >&2
    exit 1
fi
