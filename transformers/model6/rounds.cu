// Private ABI for the persistent Model 6 runner. The pinned simulator and
// renderer keep their original state layouts. Each world has one team of K POVs.
#include <cuda_runtime.h>
#include "game/sim.cuh"
#include "model6/control.cuh"
#include "sound_tick.h"

__device__ int player_at(const CS2EnvState& e, int s) {
    int h = e.num_players/2;
    return (e.controlled_idx/h)*h + (e.controlled_idx+s)%h;
}

// [previous scene, current scene, per-player HUD, ticks remaining], training split only.
// Dead players are absent in the source schema. Fill vacant slots on their sides.
__device__ void restore_scene(CS2EnvState& e, const float* row) {
    auto cur = row + 108;
    int count[2] = {};
    for (int j=0; j<10; ++j) e.players[j].alive = 0;
    for (int j=0; j<10; ++j) {
        auto p = cur + 9*j;
        if (p[7] <= 0) continue;
        int team = int(p[6])-2;
        int id = team*5 + count[team]++;
        auto m = cur + 108 + 11*j;
        auto& dst = e.players[id];
        cs2_spawn_player(&dst,team,p,p[3],int(m[6]),1);
        dst.nav_goal_site = team ? id%2 : e.bomb_site;
        dst.pitch = p[4]; dst.duck_amount = p[5]; dst.ducked = p[5] > .9f;
        dst.hp = int(p[7]);
        if (!p[8]) dst.flags |= CS2_FL_ONGROUND;
        if (row[j*9+7] > 0) {
            for (int k=0;k<3;++k) dst.vel[k] = (p[k] - row[j*9+k])*16.f;
        }
        dst.armor = int(m[0]); dst.money = int(m[1]); dst.clip = int(m[2]);
        dst.has_helmet = 0;
        if (j == int(cur[107])) e.controlled_idx = id;
    }
    for (int i=0;i<4;++i) {
        auto s = cur+90+4*i;
        auto& cloud = e.smokes[i];
        for (int k=0;k<3;++k) cloud.pos[k] = s[k];
        cloud.active = s[3]>0; cloud.ttl = s[3]; cloud.radius = 144.f; cloud.max_ttl = 23.f;
    }
    e.max_ticks = e.round_ticks_left = int(row[326]);
}

__global__ void start_worlds(CS2EnvState* worlds, const int* kind, int n, int seats, uint32_t seed,
                             int force, const float* scenes, int ns, const int* gear, int ng,
                             const __grid_constant__ CS2Map map) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n || (!force && !worlds[i].done)) return;
    uint32_t episode = force ? cs2_env_seed(seed ^ 0xb13475u,i)%65536u : worlds[i].ep_count+1u;
    uint32_t id = cs2_env_seed(seed, i);
    uint32_t rng = cs2_hash_u32(id ^ (episode*0x85ebca6bu) ^ 0x71fa8b23u);
#ifdef M6_INPLACE_WORLDS
    // One writer per world. Avoid reserving an entire environment on each
    // GPU thread's stack when evaluating alongside a large training job.
    CS2EnvState& e = worlds[i];
#else
    CS2EnvState e{};
#endif
    e.ep_count = episode;
    int k = kind[i];
    int mode = k==0 ? 0 : k==2 ? 1 : k==4 ? 4 : 2;
    cs2_env_reset(&e, &map, cs2_hash_u32(rng), mode);
    if (k==1) {
        restore_scene(e, scenes+327*(cs2_rng_u32(&rng)%ns));
    } else {
        e.controlled_idx = cs2_rng_u32(&rng)%e.num_players;
        if (k==0) e.round_ticks_left = e.max_ticks = 8*64;
        for (int j=0; j<e.num_players; ++j) {
            auto& p = e.players[j];
            if (ng) {
                auto g = gear+3*(ng*p.team+cs2_rng_u32(&rng)%ng);
                p.armor = g[0]; p.money = g[1]; p.has_helmet = 0;
                cs2_give_weapon(&p,g[2]);
            }
        }
    }
    for (int j=0;j<e.num_players;++j) e.players[j].is_bot = 1;
    for (int s=0;s<seats;++s) e.players[player_at(e,s)].is_bot = 0;
#ifndef M6_INPLACE_WORLDS
    worlds[i] = e;
#endif
}

extern "C" int m62_start(const CS2Map* m, CS2EnvState* e, const int* kind, int n, int seats,
                         uint32_t seed, int force, const float* scenes, int ns, const int* gear,
                         int ng, cudaStream_t stream) {
    if (!m || !e || !kind || n<=0 || seats<1 || seats>5 || ns<=0 || !scenes || !gear || ng<=0) return -1;
    start_worlds<<<(n+7)/8,8,0,stream>>>(e,kind,n,seats,seed,force,scenes,ns,gear,ng,*m);
    return cudaGetLastError();
}

// One shared world, separate views, caches, controls and masks. Clock and side
// are critic inputs. The actor only sees the renderer's public RGB output.
__global__ void views(const CS2EnvState* worlds, CS2EnvState* pov, float* extra, int n, int seats) {
    int i = blockIdx.x;
    if (i>=n*seats) return;
    auto& e = worlds[i/seats];
    for (int j=threadIdx.x; j<sizeof(e); j+=blockDim.x)
        ((uint8_t*)&pov[i])[j] = ((const uint8_t*)&e)[j];
    __syncthreads();
    if (threadIdx.x) return;
    int id = player_at(e,i%seats);
    pov[i].controlled_idx = id;
    auto& p = e.players[id];
    auto r = extra+8*i;
    r[0] = p.alive; r[1] = p.team; r[2] = id/9.f;
    r[3] = e.round_ticks_left/(115.f*64); r[4] = e.bomb_planted; r[5] = e.bomb_timer/40.f;
    r[6] = e.tick/(155.f*64); r[7] = e.mode/4.f;
}

extern "C" int m62_views(const CS2EnvState* e, CS2EnvState* pov, float* x, int n, int seats, cudaStream_t stream) {
    views<<<n*seats,128,0,stream>>>(e,pov,x,n,seats);
    return cudaGetLastError();
}

// Emit a terminal event exactly once, including when a seat left play earlier.
__global__ void play(CS2EnvState* worlds, const float* u, float* events, int n, int seats, int native,
                     const __grid_constant__ CS2Map map, float* audio) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n) return;
#ifdef M6_INPLACE_WORLDS
    CS2EnvState& e = worlds[i];
#else
    CS2EnvState e = worlds[i];
#endif
    bool live = !e.done;
    CS2Action actions[CS2_MAX_PLAYERS/2]{};
    int used[CS2_MAX_PLAYERS/2]{};
    for (int t=0;t<4 && !e.done;++t) {
        for (int s=0;s<seats;++s) {
            int id = player_at(e,s);
            if (!e.players[id].alive) continue;
            ++used[s];
            if (native) cs2_bot_decide(&e,id,&map,&actions[s]);
            else actions[s] = convert_control(u+((i*seats+s)*4+t)*11);
        }
        cs2_env_tick(&e, actions, &map, seats);
        if (audio) {
            float* dst = audio+(4*i+t)*SOUND_TICK;
            sound_snapshot(e,dst,dst+30*16);
        }
    }
    for (int s=0;s<seats;++s) {
        int id = player_at(e,s);
        auto r = events+8*(i*seats+s);
        bool terminal = live && e.done;
        r[0] = used[s]; r[1] = terminal;
        r[2] = terminal && e.winner ? (e.players[id].team+1 == e.winner ? 1.f : -1.f) : 0.f;
        r[3] = terminal ? e.round_win_reason : 0; r[4] = e.tick;
        r[5] = e.players[id].team; r[6] = id; r[7] = e.players[id].alive;
    }
#ifndef M6_INPLACE_WORLDS
    worlds[i] = e;
#endif
}

extern "C" int m62_step(const CS2Map* m, CS2EnvState* e, const float* u, float* events,
                        int n, int seats, int native, cudaStream_t stream) {
    play<<<(n+7)/8,8,0,stream>>>(e,u,events,n,seats,native,*m,nullptr);
    return cudaGetLastError();
}

#ifdef M6_FFA
// Independent worlds have very different paths through the simulator.
// Distribute them across SMs instead of serializing eight in one warp.
extern "C" int m68_step(const CS2Map* m, CS2EnvState* e, const float* u, float* events,
                        int n, int seats, int native, cudaStream_t stream) {
    play<<<n,1,0,stream>>>(e,u,events,n,seats,native,*m,nullptr);
    return cudaGetLastError();
}
#endif

#ifdef M7_SOUND
extern "C" int m7_sound_step(const CS2Map* m, CS2EnvState* e, const float* u, float* events,
                             int n, int seats, int native, cudaStream_t stream, float* out) {
    // Pre-zeroed by caller. Slots past a terminal tick stay silent.
#ifdef M6_FFA
    play<<<n,1,0,stream>>>(e,u,events,n,seats,native,*m,out);
#else
    play<<<(n+7)/8,8,0,stream>>>(e,u,events,n,seats,native,*m,out);
#endif
    return cudaGetLastError();
}
#endif

// Cheap deterministic boundary tests using the same host/device tick logic.
extern "C" int m62_check() {
    CS2EnvState e{};
    e.mode = 2; e.num_players = 4;
    e.players[1].alive = e.players[2].alive = 1;
    e.players[2].team = 1;
    e.max_ticks = e.round_ticks_left = 2;
    cs2_round_logic(&e);
    if (e.done) return 1; // controlled player gone, both teams still active
    auto phase = e;
    cs2_round_logic(&e);
    if (!e.done || e.winner!=2 || e.round_win_reason!=4) return 2;
    phase.bomb_planted = 1; phase.bomb_timer = 2*CS2_DT;
    cs2_round_logic(&phase);
    if (phase.done) return 3;
    cs2_round_logic(&phase);
    if (!phase.done || phase.winner!=1 || phase.round_win_reason!=2) return 4;
    return 0;
}
