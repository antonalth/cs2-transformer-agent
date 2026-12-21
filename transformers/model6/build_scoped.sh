#!/bin/bash
# New renderer and 30-seat libraries, staged apart from the original build.
set -euo pipefail
export M6_RENDER_ONLY=1
[[ -f /code/model6/build_render.sh && -f /code/model6/check_engine.sh && -d /sim/src && -d /out ]] || exit 1
if (( $# == 0 )); then set -- viewmodel team dm eval curriculum examples ffa transfer; fi
for target in "$@"; do
    echo "Building $target"
    case "$target" in
        audio|ffa-audio|viewmodel|team|dm|eval|curriculum|examples|ffa|transfer|combat|contacts) ;;
        *) exit 2 ;;
    esac
    bash /code/model6/build_render.sh "build-$target"
    # Each stage uses its own source tree and object files in the container tmpfs.
    rm -rf /tmp/src /tmp/*.cu.o
done
