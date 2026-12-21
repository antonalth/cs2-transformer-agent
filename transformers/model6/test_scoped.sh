#!/bin/bash
# Only compile temporary sources inside the checksum-verified Docker build.
set -euo pipefail
cd /sim
bash /code/model6/check_engine.sh
sha256sum --quiet --check /code/model6/adapter.sha256
cd /tmp
cp -r /sim/src .
python /code/model6/build_pov.py build-viewmodel
python /code/model6/build_rounds.py
python /code/model6/build_team.py
# Reuse the pinned test suite's synthetic collision geometry.
{
    echo '#include "game/sim.cuh"'
    sed -n '5,11p;18,149p' src/tests/test_game.cu
    cat /code/model6/test_scoped.cpp
} > scope.cpp
g++ -std=c++17 -O2 -ffp-contract=off -I src -I /code/model6 scope.cpp -o check
./check
cd /code
python -m unittest model6.test_scoped model6.test_seven model6.test_transfer \
    model6.test_squad67 model6.test_squad69 model6.test_squad7
