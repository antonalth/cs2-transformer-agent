#!/bin/bash
# Run after the paired benchmark with the clip list below. All label bars sit
# outside the 320x240 observations. No changes inside the observations.
set -euo pipefail
cd "$(dirname "$0")/../../tmp_model6/pov"
clips=(67 42 1 79 34 109)
inputs=()
for type in real base pov; do
    files=()
    for i in "${clips[@]}"; do
        file=$type-clip$i.rgb
        [[ $(stat -c %s "$file") == 14745600 ]]
        files+=("$file")
    done
    paths=$(IFS='|'; echo "${files[*]}")
    inputs+=(-f rawvideo -video_size 320x240 -pix_fmt rgb24 -framerate 16 -i "concat:$paths")
done
font=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
header="scale=1920:-1:flags=lanczos,pad=iw:ih+76:0:76:color=0x101923"
header+=",drawtext=fontfile=$font:text='Recorded POV':fontsize=31:x=26:y=20:fontcolor=white"
header+=",drawtext=fontfile=$font:text='Original simulator':fontsize=31:x=666:y=20:fontcolor=0xc6d2e3"
header+=",drawtext=fontfile=$font:text='Updated simulator':fontsize=31:x=1306:y=20:fontcolor=0x74edcd"
header+=",drawbox=x=1280:y=72:w=640:h=4:c=0x74edcd:t=fill"
ffmpeg -v error -y "${inputs[@]}" -filter_complex "hstack=inputs=3,$header" \
    -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart comparison.mp4
ffmpeg -v error -y "${inputs[@]}" -filter_complex \
    "hstack=inputs=3,select='eq(n,24)+eq(n,88)+eq(n,152)',tile=1x3:padding=2:color=0x101923,$header" \
    -frames:v 1 comparison.png
