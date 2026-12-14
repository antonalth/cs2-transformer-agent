#!/bin/bash
# Run in a private, GPU-free container, with /sim and /SHA256SUMS read-only.
set -euo pipefail
cd /sim
sha256sum --quiet --check /SHA256SUMS
# test_game.cu interleaves host tests, device tests and parity kernels.
# Select complete host-only functions in f871e70 without editing the checkout.
{
  echo '#include "game/sim.cuh"'
  sed -n '/^extern "C" void cs2_sim_reset_cpu/,/^}/p' src/game/sim.cu
  sed -n '5,11p;14,15p;18,257p;333,577p;912,922p;1164,1277p' src/tests/test_game.cu
  cat <<'CPP'
int main() {
    CS2Map map = build_test_map();
    build_test_nav(&map);
    test_bvh(&map);
    test_movement(&map);
    test_nav(&map);
    test_modes(&map);
    CS2EnvState a[8], b[8];
    float legal[CS2_LEGAL_OBS_DIM], priv[CS2_PRIV_OBS_DIM];
    for (int mode = 0; mode <= 4; ++mode) {
        cs2_sim_reset_cpu(a, 8, &map, 123, mode);
        cs2_sim_reset_cpu(b, 8, &map, 123, mode);
        int resets = 0;
        for (int step = 0; step < 128; ++step) {
            for (int i = 0; i < 8; ++i) {
                CS2Action input = act0();
                input.move_fwd = step % 2;
                float r = cs2_env_step(a+i, &input, &map, 2);
                float s = cs2_env_step(b+i, &input, &map, 2);
                cs2_extract_legal_obs(a+i, legal);
                cs2_extract_priv_obs(a+i, &map, priv);
                bool ok = isfinite(r) && r == s && !memcmp(a+i, b+i, sizeof(*a));
                for (float v : legal) ok &= isfinite(v);
                for (float v : priv) ok &= isfinite(v);
                CHECK(ok, "mode %d env %d step %d", mode, i, step);
                if (a[i].done) {
                    ++resets;
                    cs2_env_auto_reset(a+i, &map);
                    cs2_env_auto_reset(b+i, &map);
                }
            }
        }
        printf("CPU replay mode=%d steps=1024 resets=%d\n", mode, resets);
    }
    printf("CPU subset: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
CPP
} >/tmp/sim.cpp
g++ -std=c++17 -O2 -ffp-contract=off -I src /tmp/sim.cpp -o /tmp/sim
/tmp/sim
