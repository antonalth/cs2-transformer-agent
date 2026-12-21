#!/bin/bash
set -euo pipefail
umask 077
mkdir -p "$XDG_RUNTIME_DIR"
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
dbus-daemon --session --address="$DBUS_SESSION_BUS_ADDRESS" --fork --nopidfile
pipewire > /tmp/pw.log 2>&1 &
wireplumber > /tmp/wp.log 2>&1 &
pipewire-pulse > /tmp/pulse.log 2>&1 &
LIBGL_ALWAYS_SOFTWARE=1 __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json Xvfb "$DISPLAY" -screen 0 1280x800x24 -nolisten tcp -noreset &
for i in {1..100}; do if xdpyinfo >/dev/null 2>&1; then break; fi; sleep .1; done
xdpyinfo >/dev/null
openbox >/tmp/wm.log 2>&1 &
# The TLS gateway shares only the network namespace. No VNC port is published.
x11vnc -display "$DISPLAY" -listen 127.0.0.1 -localhost -rfbport 5900 -forever \
    -nopw -noipv6 -noxdamage -noshm -quiet -nosel -noclipboard >/tmp/vnc.log 2>&1 &
vnc=$!
echo "Steam desktop ready"
if [[ ${ARENA_SMOKE:-0} == 1 ]]; then
    bash game.sh vkcube
    exit
fi
# Keep the login UI on software GL. The game wrapper switches to Vulkan.
env -u __GLX_VENDOR_LIBRARY_NAME -u GBM_BACKEND LIBGL_ALWAYS_SOFTWARE=1 \
    steam -nochatui -nofriendsui > /tmp/steam.log 2>&1 &
wait "$vnc"
