FROM archlinux:base@sha256:41533ff3bb032b592d715e3b9cb77853bb2135778af096eb618cec6e80eac08c
RUN printf '\n[multilib]\nInclude = /etc/pacman.d/mirrorlist\n' >> /etc/pacman.conf && \
    printf 'Server = https://geo.mirror.pkgbuild.com/$repo/os/$arch\nServer = https://mirror.rackspace.com/archlinux/$repo/os/$arch\n' > /etc/pacman.d/mirrorlist && \
    sed -i 's/^#*ParallelDownloads.*/ParallelDownloads = 12/' /etc/pacman.conf && \
    pacman -Syu --noconfirm --needed steam gamescope xorg-xwayland xorg-server-xvfb x11vnc \
      xorg-xdpyinfo xorg-xprop openbox dbus procps-ng ttf-liberation noto-fonts \
      pipewire pipewire-pulse wireplumber libpulse gst-plugin-pipewire gst-plugins-base \
      gst-plugins-good python-gobject python-aiohttp python-numpy python-pillow \
      vulkan-icd-loader vulkan-tools vulkan-swrast lib32-vulkan-swrast lib32-vulkan-icd-loader lib32-mesa lib32-libpulse \
      lib32-libxtst lib32-libxrandr lib32-libxinerama lib32-libxcursor lib32-libxi \
      lib32-fontconfig lib32-alsa-plugins openssl xdotool && pacman -Scc --noconfirm
RUN curl -fsSL --retry 3 https://codeload.github.com/novnc/noVNC/tar.gz/refs/tags/v1.6.0 -o /tmp/ui.tgz && \
    mkdir /opt/novnc && tar xzf /tmp/ui.tgz --strip-components=1 -C /opt/novnc && \
    rm /tmp/ui.tgz && useradd --create-home --uid 2001 --shell /bin/bash steam1
ENV NVIDIA_DRIVER_CAPABILITIES=graphics,display,utility,compute,video
USER steam1
ENV HOME=/home/steam1 USER=steam1 XDG_RUNTIME_DIR=/tmp/xdg DISPLAY=:7
WORKDIR /opt/arena
ENTRYPOINT ["bash","/opt/arena/start.sh"]
