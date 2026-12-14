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
test ! -e de_dust2.cs2map || { echo "Select an empty M6_EXPORT directory for a new bake" >&2; exit 1; }
game=/steam/game/csgo
vrf() { /vrf/Source2Viewer-CLI -q --game "$game" -i "$game/maps/de_dust2.vpk" "$@"; }
vrf -f maps/de_dust2.nav -o navs
vrf -f maps/de_dust2/entities/default_ents.vents_c,maps/de_dust2/lightmaps/irradiance.vtex_c,maps/de_dust2/lightmaps/direct_light_shadows.vtex_c -o /export -d
vrf -f maps/de_dust2/world.vwrld_c -o /export/world.glb --gltf_export_format glb --gltf_export_materials
vrf -f maps/de_dust2/world_physics.vmdl_c -o /export/world_physics.glb --gltf_export_format glb
/vrf/Source2Viewer-CLI -i "$game/pak01_dir.vpk" -f materials/skybox/sky_de_dust2_exr_908a35ba.vtex_c -o /export/sky.exr -d
python /code/model6/lightmaps.py maps/de_dust2/lightmaps lightmaps/de_dust2
OMP_NUM_THREADS=6 /tmp/bake/out/bin/map_compiler de_dust2 /export de_dust2.cs2map.tmp /export /export/sky.exr | tee bake.log
mv de_dust2.cs2map.tmp de_dust2.cs2map
