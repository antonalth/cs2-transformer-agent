#!/bin/bash
# Inside the offline Docker launcher, with read-only Steam and Source 2 Viewer mounts.
set -euo pipefail
cd /vrf
sha256sum -c - <<'HASH'
2df075458202b3c557476eb8a193f9262c0605acdd064e0979a0aa8fcde38bdc  Source2Viewer-CLI
ba110fe729864e5ac9feff58e7644d9ec512a66781ed5e94cd1ec31a212b14f5  libSkiaSharp.so
3c0a4b91c8b59fac79a2d4961decc52a74e8e611dd869ef4366f41ce1ba8f223  libspirv-cross.so
HASH
cd /sim
bash /code/model6/check_engine.sh
mkdir -p /tmp/bake
cp -r Makefile src third_party /tmp/bake/
make -C /tmp/bake CUDA_ARCH=sm_120 out/bin/map_compiler
cd /export
map=${1:-de_dust2}
case "$map" in
    de_dust2) sky=skybox/sky_de_dust2_exr_908a35ba ;;
    de_mirage) sky=skybox/sky_de_mirage_exr_71e5f2a1 ;;
    de_inferno) sky=de_inferno/skybox/inferno_sky_01_exr_773ad3d7 ;;
    de_nuke) sky=skybox/sky_de_nuke_exr_f04e84b2 ;;
    de_overpass) sky=skybox/sky_de_overpass_01_exr_f8534391 ;;
    de_anubis) sky=skybox/sky_de_annubis_exr_2c5e0b53 ;;
    de_ancient) sky=skybox/sky_hr_aztec_02_exr_f84f8de9 ;;
    *) exit 2 ;;
esac
test ! -e "$map.cs2map" || { echo "Select an empty M6_EXPORT directory for a new bake" >&2; exit 1; }
game=/steam/game/csgo
vrf() { /vrf/Source2Viewer-CLI -q --game "$game" -i "$game/maps/$map.vpk" "$@"; }
vrf -f "maps/$map.nav" -o navs
vrf -f "maps/$map/entities/default_ents.vents_c,maps/$map/lightmaps/irradiance.vtex_c,maps/$map/lightmaps/direct_light_shadows.vtex_c" -o /export -d
if [[ $map =~ ^de_(overpass|anubis|ancient)$ ]]; then
    # The compiler has no built-in entity bounds for these three maps.
    while read -r model; do
        [[ $model =~ ^maps/$map/entities/[[:alnum:]_]+\.vmdl$ ]] || exit 2
        vrf -f "${model}_c" -o "/export/${model%.vmdl}.glb" --gltf_export_format glb
    done < <(awk -F'"' '/^====/{site=0} /"func_bomb_target"/{site=1} site && /^model /{print $2}' "maps/$map/entities/default_ents.vents")
fi
vrf -f "maps/$map/world.vwrld_c" -o /export/world.glb --gltf_export_format glb --gltf_export_materials
vrf -f "maps/$map/world_physics.vmdl_c" -o /export/world_physics.glb --gltf_export_format glb
/vrf/Source2Viewer-CLI -i "$game/pak01_dir.vpk" -f "materials/$sky.vtex_c" -o /export/sky.exr -d
python /code/model6/lightmaps.py "maps/$map/lightmaps" "lightmaps/$map"
OMP_NUM_THREADS=6 /tmp/bake/out/bin/map_compiler "$map" /export "$map.cs2map.tmp" /export /export/sky.exr | tee bake.log
mv "$map.cs2map.tmp" "$map.cs2map"
