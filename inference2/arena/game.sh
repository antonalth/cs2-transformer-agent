#!/bin/bash
# Steam launch options: bash /opt/arena/game.sh %command%
set -euo pipefail
unset LIBGL_ALWAYS_SOFTWARE
export XDG_RUNTIME_DIR=/tmp/xdg DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/xdg/bus
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
height=${ARENA_HEIGHT:-480}
hz=64
case "$height" in
    480|720) width=$((height * 4 / 3)) ;;
    *) exit 2 ;;
esac
export ARENA_HEIGHT=$height
env -u LD_LIBRARY_PATH -u LD_PRELOAD /usr/bin/python -B /opt/arena/capture.py >/tmp/capture.log 2>&1 &
capture=$!
trap 'kill "$capture" ${driver:-} 2>/dev/null || true' EXIT
if [[ ${ARENA_SMOKE:-0} != 1 ]]; then
    cfg="$HOME/.local/share/Steam/steamapps/common/Counter-Strike Global Offensive/game/csgo/cfg"
    test -s "$cfg/arena_join.cfg"
    cp /opt/arena/arena_pov.cfg "$cfg/arena_pov.cfg"
    set -- "$@" -insecure -novid -windowed -w "$width" -h "$height" +exec arena_pov.cfg
    if [[ -s "$cfg/arena_player.cfg" ]]; then
        cp /opt/arena/player.cfg "$cfg/arena_player.cfg"
        hz=256
        set -- "$@" +exec arena_player.cfg +fps_max "$hz"
        (umask 027; unset LD_LIBRARY_PATH LD_PRELOAD; for _ in {1..120}; do
            if [[ -S /tmp/.X11-unix/X0 ]]; then
                exec /usr/bin/python -Bu /opt/arena/player_input.py
            fi
            sleep .25
        done) >/tmp/arena-input.log 2>&1 &
        driver=$!
    fi
    set -- "$@" +exec arena_join.cfg
fi
gamescope --backend headless -W "$width" -H "$height" -w "$width" -h "$height" -r "$hz" -- "$@"
