#!/bin/bash
set -euo pipefail
cd /sim
bash /code/model6/check_engine.sh
sha256sum --quiet --check /code/model6/adapter.sha256
cd /optix
sha256sum --quiet -c /code/model6/optix.sha256
cd /sim
if [[ ${1:-} == bake-viewmodel ]]; then
    mkdir -p /out/viewmodel
    g++ -O2 -Wall -std=c++20 -fopenmp -I src -I third_party src/tools/model_compiler.cpp -o /tmp/bake
    OMP_NUM_THREADS=5 /tmp/bake /characters /characters/weapons/models /out/viewmodel/players.cs2mdl.tmp
    mv /out/viewmodel/players.cs2mdl{.tmp,}
    exit
fi
if [[ ${1:-} == bake-characters ]]; then
    mkdir -p /out/character
    python /code/model6/bake_characters.py
    g++ -O2 -Wall -std=c++20 -fopenmp -I src -I third_party /tmp/characters.cpp -o /tmp/bake
    OMP_NUM_THREADS=5 /tmp/bake /characters /characters/weapons/models /out/character/players.cs2mdl.tmp
    mv /out/character/players.cs2mdl{.tmp,}
    exit
fi
if [[ ${1:-} == bake-players ]]; then
    mkdir -p /out/mesh
    g++ -O2 -Wall -std=c++20 -fopenmp -I src -I third_party /code/model6/players.cpp -o /tmp/players
    /tmp/players /out/mesh/players.cs2mdl
    exit
fi
out=/out
if [[ ${1:-} == build-pov || ${1:-} == build-mesh || ${1:-} == build-character || ${1:-} == build-viewmodel ]]; then
    out=/out/${1#build-}
    mkdir -p "$out"
    cp -r src /tmp/
    cd /tmp
    python /code/model6/build_pov.py "$1"
fi
nvcc=(/usr/local/cuda/bin/nvcc -std=c++17 -arch=sm_120 -O3 -I /optix/include -I src -I /sim/third_party)
if [[ ${1:-} == build-combat || ${1:-} == build-contacts ]]; then
    cp -r src /tmp/
    cd /tmp
    python /code/model6/build_pov.py build-viewmodel
    python /code/model6/build_rounds.py
    python /code/model6/build_team.py --ffa
    if [[ $1 == build-contacts ]]; then
        sed '/^#include <cuda/d; /^extern "C" int cs2_map_load_host/,$d' src/engine/map_loader.cu >host_loader.h
        g++ -O3 -ffp-contract=off -fopenmp -fPIC -shared -std=c++17 -I src -I . \
            /code/model6/pro_contacts.cpp -o /tmp/libcontacts.so
        mkdir -p /out/curriculum
        cp /tmp/libcontacts.so /out/curriculum/libcontacts.so.tmp
        mv /out/curriculum/libcontacts.so{.tmp,}
        exit
    fi
    "${nvcc[@]}" -DM6_FFA -DM6_INPLACE_WORLDS --fmad=false -Xcompiler=-fPIC -shared \
        /code/model6/pro_combat.cu -o /tmp/libcombat.so
    mkdir -p /out/curriculum
    cp /tmp/libcombat.so /out/curriculum/libcombat.so.tmp
    mv /out/curriculum/libcombat.so{.tmp,}
    exit
fi
if [[ ${1:-} == build-ffa-audio || ${1:-} == build-audio || ${1:-} == build-transfer || ${1:-} == build-team || ${1:-} == build-dm || ${1:-} == build-curriculum || ${1:-} == build-eval || ${1:-} == build-ffa || ${1:-} == build-examples ]]; then
    out=/out/team
    mkdir -p "$out"
    cp -r src /tmp/
    cd /tmp
    python /code/model6/build_pov.py build-viewmodel
    python /code/model6/build_rounds.py
    defs=()
    if [[ $1 == build-ffa || $1 == build-ffa-audio || $1 == build-transfer ]]; then
        defs=(-DM6_FFA -DM6_INPLACE_WORLDS)
        python /code/model6/build_team.py --ffa
        if [[ $1 == build-ffa-audio ]]; then
            "${nvcc[@]}" "${defs[@]}" -DM7_SOUND --fmad=false -Xcompiler=-fPIC -shared /code/model6/team.cu \
                -L/out/team -lm6render -Xlinker -rpath -Xlinker '$ORIGIN/../team' -o /tmp/libffa_sound.so
            cp /tmp/libffa_sound.so /out/curriculum/libffa_sound.so.tmp
            mv /out/curriculum/libffa_sound.so{.tmp,}
            exit
        fi
        if [[ $1 == build-transfer ]]; then
            "${nvcc[@]}" "${defs[@]}" --fmad=false -Xcompiler=-fPIC -shared /code/model6/dm_transfer.cu \
                -L/out/team -lm6render -Xlinker -rpath -Xlinker '$ORIGIN/../team' -o /tmp/libtransfer.so
            mkdir -p /out/curriculum
            cp /tmp/libtransfer.so /out/curriculum/libtransfer.so.tmp
            mv /out/curriculum/libtransfer.so{.tmp,}
            exit
        fi
    else
        python /code/model6/build_team.py
    fi
    if [[ $1 == build-eval ]]; then
        # Link to the existing renderer for identical lighting, geometry and OptiX code.
        python /code/model6/build_eval.py
        "${nvcc[@]}" -Xcompiler=-fPIC -shared src/model6/render.cu -Xlinker -Bsymbolic \
            -L/out/team -lm6render -Xlinker -rpath -Xlinker '$ORIGIN' -o /tmp/libeval.so
        "${nvcc[@]}" -DM6_INPLACE_WORLDS --fmad=false -Xcompiler=-fPIC -shared /code/model6/team.cu \
            -L/out/team -lm6render -Xlinker -rpath -Xlinker '$ORIGIN' -o /tmp/libeval_sim.so
        /usr/local/cuda/bin/cuobjdump --dump-resource-usage /tmp/libeval_sim.so
        for target in libeval.so libeval_sim.so; do
            cp "/tmp/$target" "/out/team/$target.tmp"
            mv "/out/team/$target.tmp" "/out/team/$target"
        done
        exit
    fi
    if [[ $1 == build-audio || $1 == build-curriculum || $1 == build-examples || $1 == build-ffa ]]; then
        # New library names keep live training jobs and legacy results intact.
        mkdir -p /out/curriculum
        sed '/^#include <cuda/d; /^extern "C" int cs2_map_load_host/,$d' src/engine/map_loader.cu >host_loader.h
        sed 's/^__device__ /static inline /' src/model6/control.cuh >controls.h
        g++ "${defs[@]}" -O3 -ffp-contract=off -fopenmp -fPIC -shared -std=c++17 -I src -I . \
            /code/model6/dm_probe.cpp -o /tmp/libprobe.so
        if [[ $1 == build-audio ]]; then
            "${nvcc[@]}" -DM7_SOUND -DM6_INPLACE_WORLDS --fmad=false -Xcompiler=-fPIC -shared /code/model6/team.cu \
                -L/out/team -lm6render -Xlinker -rpath -Xlinker '$ORIGIN' -o /tmp/libsound_sim.so
            cp /tmp/libprobe.so /out/curriculum/libsound_examples.so.tmp
            cp /tmp/libsound_sim.so /out/team/libsound_sim.so.tmp
            mv /out/curriculum/libsound_examples.so{.tmp,}
            mv /out/team/libsound_sim.so{.tmp,}
            exit
        fi
        if [[ $1 == build-ffa ]]; then
            "${nvcc[@]}" "${defs[@]}" --fmad=false -Xcompiler=-fPIC -shared /code/model6/team.cu \
                -L/out/team -lm6render -Xlinker -rpath -Xlinker '$ORIGIN/../team' -o /tmp/libffa.so
            cp /tmp/libprobe.so /out/curriculum/libffa_examples.so.tmp
            cp /tmp/libffa.so /out/curriculum/libffa.so.tmp
            mv /out/curriculum/libffa_examples.so{.tmp,}
            mv /out/curriculum/libffa.so{.tmp,}
            exit
        fi
        if [[ $1 == build-examples ]]; then
            cp /tmp/libprobe.so /out/curriculum/libexamples.so.tmp
            mv /out/curriculum/libexamples.so{.tmp,}
            exit
        fi
        "${nvcc[@]}" --fmad=false -Xcompiler=-fPIC -shared /code/model6/team.cu \
            -L/out/team -lm6render -Xlinker -rpath -Xlinker '$ORIGIN/../team' -o /tmp/libcurriculum.so
        for target in libprobe.so libcurriculum.so; do
            cp "/tmp/$target" "/out/curriculum/$target.tmp"
            mv "/out/curriculum/$target.tmp" "/out/curriculum/$target"
        done
        exit
    fi
    if [[ $1 == build-dm ]]; then
        "${nvcc[@]}" --fmad=false -Xcompiler=-fPIC -shared /code/model6/team.cu \
            -L/out/team -lm6render -Xlinker -rpath -Xlinker '$ORIGIN' -o /tmp/libteam.so
        cp /tmp/libteam.so /out/team/libteam.so.tmp
        mv /out/team/libteam.so{.tmp,}
        exit
    fi
fi
if [[ ${1:-} == build-rounds ]]; then
    cp -r src /tmp/
    cd /tmp
    python /code/model6/build_rounds.py
    "${nvcc[@]}" --fmad=false -Xcompiler=-fPIC -shared /code/model6/rounds.cu \
        -L/out/viewmodel -Xlinker --no-as-needed -lm6sim -lm6render -Xlinker -rpath -Xlinker '$ORIGIN' -o /tmp/librounds.so
    cp /tmp/librounds.so /out/viewmodel/librounds.so.tmp
    mv /out/viewmodel/librounds.so{.tmp,}
    exit
fi
if [[ ${1:-} == build-loop ]]; then
    "${nvcc[@]}" --fmad=false -Xcompiler=-fPIC -shared src/model6/loop.cu \
        -L/out -lm6render -Xlinker -rpath -Xlinker '$ORIGIN' -o /tmp/libm6sim.so
    cp /tmp/libm6sim.so /out/
fi
if [[ ${1:-} == build-loop || ${1:-} == build-parity ]]; then
    "${nvcc[@]}" --fmad=false src/model6/loop_parity.cu -L/out -lm6sim \
        -Xlinker -rpath -Xlinker '$ORIGIN' -o /tmp/loop_parity
    cp /tmp/loop_parity /out/
    exit
fi
if [[ ${M7_LABELS:-0} == 1 ]]; then python /code/model6/build_perception.py; fi
"${nvcc[@]}" --optix-ir src/renderer/optix_device.cu -o /tmp/optix_device.optixir
for src in src/model6/render.cu src/renderer/{raytracer,wavefront,optix}.cu; do
    opts=()
    if [[ $src == *wavefront* ]]; then opts+=(--fmad=false); fi
    "${nvcc[@]}" -Xcompiler=-fPIC "${opts[@]}" -c "$src" -o "/tmp/$(basename "$src").o" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"${nvcc[@]}" -shared /tmp/*.cu.o -ldl -o /tmp/libm6render.so
cp /tmp/{optix_device.optixir,libm6render.so} "$out/"
if [[ $out != /out && $out != /out/team && ${M6_RENDER_ONLY:-0} != 1 ]]; then cp /out/libm6sim.so "$out/"; fi
