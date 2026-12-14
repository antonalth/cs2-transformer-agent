#!/bin/bash
set -euo pipefail
cd /sim
sha256sum --quiet --check /SHA256SUMS
sha256sum --quiet --check /code/model6/adapter.sha256
cd /optix
sha256sum --quiet -c /code/model6/optix.sha256
cd /sim
nvcc=(/usr/local/cuda/bin/nvcc -std=c++17 -arch=sm_120 -O3 -I /optix/include -I src -I third_party)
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
"${nvcc[@]}" --optix-ir src/renderer/optix_device.cu -o /tmp/optix_device.optixir
for src in src/model6/render.cu src/renderer/{raytracer,wavefront,optix}.cu; do
    opts=()
    if [[ $src == *wavefront* ]]; then opts+=(--fmad=false); fi
    "${nvcc[@]}" -Xcompiler=-fPIC "${opts[@]}" -c "$src" -o "/tmp/$(basename "$src").o" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"${nvcc[@]}" -shared /tmp/*.cu.o -ldl -o /tmp/libm6render.so
cp /tmp/{optix_device.optixir,libm6render.so} /out/
