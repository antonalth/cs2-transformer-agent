#!/bin/bash
# Export the actual 16 Hz input frames, placing all labels above the images.
set -euo pipefail
cd "$(dirname "$0")/../../tmp_model6"
case ${1:-mesh} in
    mesh) cd mesh; profiles=(real pov mesh aug); label="New 3D players" ;;
    character) cd character; profiles=(real mesh character aug); label="Imported characters" ;;
    viewmodel) cd viewmodel; profiles=(real character viewmodel aug); label="3D first-person models" ;;
    *) exit 2 ;;
esac
clips=(109 67 97 42 36 12)
if [[ ${1:-mesh} == character ]]; then clips=(109 67 79 34 42 97); fi
if [[ ${1:-mesh} == viewmodel ]]; then clips=(109 0 42 79 80 34); fi
inputs=()
for type in "${profiles[@]}"; do
    files=()
    for i in "${clips[@]}"; do
        file=$type-$i.rgb
        [[ $(stat -c %s "$file") == 14745600 ]]
        files+=("$file")
    done
    paths=$(IFS='|'; echo "${files[*]}")
    inputs+=(-f rawvideo -video_size 320x240 -pix_fmt rgb24 -framerate 16 -i "concat:$paths")
done
font=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
header="scale=1920:-1:flags=lanczos,pad=iw:ih+62:0:62:color=0x101923"
header+=",drawtext=fontfile=$font:text='Recorded POV':fontsize=26:x=20:y=16:fontcolor=white"
header+=",drawtext=fontfile=$font:text='Previous simulator':fontsize=26:x=500:y=16:fontcolor=0xc6d2e3"
header+=",drawtext=fontfile=$font:text='$label':fontsize=26:x=980:y=16:fontcolor=0x74edcd"
video_header=$header
if [[ ${1:-mesh} == viewmodel ]]; then
    hidden=()
    for j in "${!clips[@]}"; do
        foreground=$(<"foreground-${clips[j]}.txt")
        [[ $foreground == hidden || $foreground == visible ]]
        if [[ $foreground == hidden && $j -lt 3 ]]; then hidden+=("$((j+1))"); fi
        video_header+=",drawtext=fontfile=$font:text='Training  /  Foreground $foreground':fontsize=23:x=1456:y=18:fontcolor=0xf9cb82:enable='between(n,$((j*64)),$((j*64+63)))'"
    done
    caption="Randomized training"
    if ((${#hidden[@]})); then caption="Training  /  Hidden on row ${hidden[*]}"; fi
    header+=",drawtext=fontfile=$font:text='$caption':fontsize=23:x=1456:y=18:fontcolor=0xf9cb82"
else
    header+=",drawtext=fontfile=$font:text='Randomized training':fontsize=26:x=1460:y=16:fontcolor=0xf9cb82"
    video_header=$header
fi
ffmpeg -v error -y "${inputs[@]}" -filter_complex "hstack=inputs=4,$video_header" \
    -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart comparison.mp4
ffmpeg -v error -y "${inputs[@]}" -filter_complex \
    "hstack=inputs=4,select='eq(n,24)+eq(n,88)+eq(n,152)',tile=1x3:padding=2:color=0x101923,$header" \
    -frames:v 1 comparison.png
ffmpeg -v error -y -f rawvideo -s 320x240 -pix_fmt rgb24 -i variants-109.rgb \
    -vf 'tile=4x3:padding=2:color=0x101923' -frames:v 1 variations.png
