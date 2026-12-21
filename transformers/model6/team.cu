// Extended training ABI. All 30 participants share a single simulator world.
// The normal round path uses the same ten participants as the legacy build.
#include "rounds.cu"
#include "renderer/wavefront.h"
static_assert(CS2_MAX_PLAYERS == 30);

extern "C" int m63_bytes() { return sizeof(CS2EnvState); }

extern "C" int m63_view(const CS2Map* m, const CS2EnvState* pov, uint8_t* rgb, int n, cudaStream_t stream) {
    CS2RenderConfig cfg{};
    cfg.width = 320; cfg.height = 240; cfg.fov_deg = 90.f;
    cfg.draw_players = 1; cfg.aa_samples = 1;
    return cs2_render_fast_batch_gpu(pov, n, m, &cfg, 2, rgb, nullptr, stream);
}

#include "dm_mode.cuh"

// Run after native resets and after each four-tick decision. A player reset
// does not end the episode or give the other 29 players a fresh memory.
__global__ void respawn(CS2EnvState* worlds, int n, int seats, const float* points, int num,
                        const int* gear, int ng, int spacing, int reaction,
                        const __grid_constant__ CS2Map map, bool solo) {
    int i = blockIdx.x;
    if (i<n) dm_respawn(worlds[i],map,seats,points,num,gear,ng,spacing,reaction,solo);
}

extern "C" int m64_respawn(const CS2Map* m, CS2EnvState* e, int n, int seats, const float* pts,
                            int num, const int* gear, int ng, int spacing, int reaction, cudaStream_t stream) {
    if (spacing<0 || spacing>4096 || reaction<0 || reaction>127) return -1;
    if (seats<1 || seats>15 || ng<=0 || num<=0 || !pts || !gear) return -1;
    respawn<<<n,1,0,stream>>>(e,n,seats,pts,num,gear,ng,spacing,reaction,*m,false);
    return cudaGetLastError();
}

#ifdef M6_FFA
extern "C" int m68_solo(const CS2Map* m, CS2EnvState* e, int n, int half, const float* pts,
                         int num, const int* gear, int ng, int spacing, int reaction, cudaStream_t stream) {
    if (spacing<1 || spacing>4096 || reaction<0 || reaction>127) return -1;
    if (half<1 || half>15 || ng<=0 || num<=0 || !pts || !gear) return -1;
    respawn<<<n,1,0,stream>>>(e,n,half,pts,num,gear,ng,spacing,reaction,*m,true);
    return cudaGetLastError();
}
#endif

extern "C" int m63_respawn(const CS2Map* m, CS2EnvState* e, int n, int seats, const float* pts,
                            int num, const int* gear, int ng, cudaStream_t stream) {
    return m64_respawn(m,e,n,seats,pts,num,gear,ng,0,0,stream);
}

// Diagnostics and critic data are completely separate from the RGB cameras.
// Contact is a conservative in-frustum, unobstructed opponent eye-point test.
__global__ void inspect_world(const CS2EnvState* worlds, int n, float* rows, int contact,
                              const __grid_constant__ CS2Map map) {
    int i = blockIdx.x, j=threadIdx.x;
    if (i>=n || j>=30) return;
    auto& e = worlds[i];
    float* row = rows + (30*i+j)*14;
    for (int k=0;k<14;++k) row[k] = 0;
    if (j>=e.num_players) return;
    auto& p = e.players[j];
    row[9] = p.kills; row[10] = p.deaths; row[11] = p.damage_dealt; row[13] = p.is_bot;
    if (!p.alive) {
        if (dm_ffa && !contact) row[12] = p.pad_vis6;
        return;
    }
    for (int k=0;k<3;++k) row[k] = p.pos[k];
    row[3] = p.yaw; row[4] = p.pitch; row[5] = p.duck_amount;
    row[6] = 2+p.team; row[7] = p.hp; row[8] = !(p.flags & CS2_FL_ONGROUND);
    if (!contact || p.is_bot) return;
    row[12] = dm_visible(e,j,map);
}

extern "C" int m63_state(const CS2Map* m, const CS2EnvState* e, int n, float* data,
                          int contact, cudaStream_t stream) {
    inspect_world<<<n,32,0,stream>>>(e,n,data,contact,*m);
    return cudaGetLastError();
}
