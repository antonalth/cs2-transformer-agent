// GPU-free paired simulation. Same map, spawn algorithm, game ticks, and
// visibility test as the CUDA rollout. Controllers here do not render frames.
#include "dm_mode.cuh"
#include "host_loader.h"
#include "controls.h"
#include "sound_tick.h"

static_assert(CS2_MAX_PLAYERS == 30);

static int simulate(int worlds, int frames, int seats, int spacing, int reaction, uint32_t seed,
                        const float* points, int num, const int* gear, int ng,
                        const float* clips, int nclips, int length, float* results,
                        CS2EnvState* snapshots, float* labels, int perturb=0, float* sound=nullptr) {
    if (worlds<1 || frames<1 || frames>960 || seats<5 || seats>15 || spacing<0 || spacing>4096 ||
        reaction<0 || reaction>127 || !points || num<1 || !gear || ng<1 || !results ||
        (clips && (nclips<1 || length<1))) return -1;
    CS2Map map{};
    if (load_map_file("/assets/de_dust2.cs2map", &map)) return -2;
    int bad = 0;
    #pragma omp parallel for reduction(+:bad) schedule(dynamic)
    for (int i=0; i<worlds; ++i) {
        CS2EnvState e{};
        e.ep_count = cs2_env_seed(seed ^ 0xb13475u,i)%65536u;
        uint32_t id = cs2_env_seed(seed,i);
        uint32_t rng = cs2_hash_u32(id ^ (e.ep_count*0x85ebca6bu) ^ 0x71fa8b23u);
        cs2_env_reset(&e, &map, cs2_hash_u32(rng), 2);
        e.controlled_idx = cs2_rng_u32(&rng)%e.num_players;
        // A separate stream keeps the recorded inputs invariant across spawn
        // layouts, even if the simulator consumes more random numbers.
        uint32_t input = cs2_hash_u32(id ^ 0x913a55u);
        uint32_t jitter = cs2_hash_u32(id ^ 0x694d51u);
        int clip[15]{};
        for (int t=0; t<frames; ++t) {
            dm_respawn(e,map,seats,points,num,gear,ng,spacing,reaction);
            // Training only. Disturb the camera before observing, then record
            // the unmodified controller's response to that same world.
            if (perturb) {
                for (int j=e.controlled_idx;j<e.controlled_idx+seats;++j) {
                    if (cs2_rng_range(&jitter,0.f,1.f) >= (dm_visible(e,j,map) ? .36f : .07f)) continue;
                    float width = (cs2_rng_u32(&jitter)%2) ? 32.f : 12.f;
                    cs2_apply_look(&e.players[j],cs2_rng_range(&jitter,-width,width),
                                   cs2_rng_range(&jitter,-.4f*width,.4f*width));
                }
            }
            if (snapshots) snapshots[t*worlds+i] = e;
            int base = e.controlled_idx;
            if (t==0) {
                for (int j=0; j<2*seats; ++j) {
                    bool bot = j/seats != base/seats;
                    bad += !e.players[j].alive || e.players[j].is_bot != bot;
                    bad += cs2_bot_reaction_ticks(&e,j) != (bot && reaction ? reaction : 12);
                }
            }
            float* rows = results + ((t*worlds+i)*seats)*6;
            for (int j=0; j<seats; ++j) {
                auto& p = e.players[base+j];
                auto r = rows + j*6;
                r[0] = dm_visible(e,base+j,map);
                r[1] = p.damage_dealt; r[2] = p.hp; r[3] = p.kills; r[4] = p.deaths; r[5] = 0;
                if (clips && t%length == 0) clip[j] = cs2_rng_u32(&input)%nclips;
            }
            for (int k=0;k<4;++k) {
                CS2Action actions[15]{};
                for (int j=0;j<seats;++j) {
                    if (!e.players[base+j].alive) continue;
                    rows[j*6+5] += 1;
                    if (clips) actions[j] = convert_control(clips + ((clip[j]*length+t%length)*4+k)*11);
                    else cs2_bot_decide(&e,base+j,&map,&actions[j]);
                    if (labels) {
                        // Same convention as convert_control. Ignore inputs beyond the terminal tick.
                        const auto& a = actions[j];
                        float* u = labels + ((((t*worlds+i)*seats+j)*4+k)*11);
                        u[0] = a.delta_yaw; u[1] = -a.delta_pitch;
                        u[2] = a.move_right < 0 ? 1 : a.move_right > 0 ? 2 : 0;
                        u[3] = a.move_fwd > 0 ? 1 : a.move_fwd < 0 ? 2 : 0;
                        constexpr uint32_t bits[] = {CS2_BTN_JUMP, CS2_BTN_DUCK, CS2_BTN_WALK,
                            CS2_BTN_USE, CS2_BTN_RELOAD, CS2_BTN_ATTACK, CS2_BTN_ATTACK2};
                        for (int b=0;b<7;++b) u[b+4] = (a.buttons & bits[b]) != 0;
                    }
                }
                cs2_env_tick(&e,actions,&map,seats);
                if (sound) {
                    auto dst = sound+(((size_t)t*worlds+i)*4+k)*SOUND_TICK;
                    sound_snapshot(e,dst,dst+30*16);
                }
            }
            for (int j=0; j<seats; ++j) {
                auto& p = e.players[base+j];
                auto r = rows + j*6;
                r[1] = fmaxf(0,p.damage_dealt-r[1]); r[2] = fmaxf(0,r[2]-p.hp);
                r[3] = p.kills-r[3]; r[4] = p.deaths-r[4];
                bad += r[5] < 1 || r[4] != float(!p.alive);
            }
            bad += e.tick != (t+1)*4 || e.done != (t==959);
        }
    }
    unmap_whole(map.file_buf,map.file_size);
    return bad;
}

extern "C" int dm_probe(int worlds, int frames, int seats, int spacing, int reaction, uint32_t seed,
                        const float* points, int num, const int* gear, int ng,
                        const float* clips, int nclips, int length, float* results) {
    return simulate(worlds,frames,seats,spacing,reaction,seed,points,num,gear,ng,
                    clips,nclips,length,results,nullptr,nullptr);
}

extern "C" int dm_bytes() { return sizeof(CS2EnvState); }

extern "C" int dm_examples_v2(int worlds, int frames, int seats, int spacing, int reaction, uint32_t seed,
                           const float* points, int num, const int* gear, int ng,
                           float* results, CS2EnvState* snapshots, float* labels, int perturb) {
    if (!snapshots || !labels) return -1;
    return simulate(worlds,frames,seats,spacing,reaction,seed,points,num,gear,ng,
                    nullptr,0,0,results,snapshots,labels,perturb);
}

extern "C" int dm_sound(int worlds, int frames, int seats, int spacing, int reaction, uint32_t seed,
                        const float* points, int num, const int* gear, int ng, float* results,
                        CS2EnvState* snapshots, float* labels, int perturb, float* out) {
    if (!snapshots || !labels || !out) return -1;
    return simulate(worlds,frames,seats,spacing,reaction,seed,points,num,gear,ng,
                    nullptr,0,0,results,snapshots,labels,perturb,out);
}

// Training labels only. The visual actor never receives simulator coordinates.
extern "C" int dm_annotations(const CS2EnvState* states, int n, int seats, float* out) {
    if (!states || n < 1 || seats < 5 || seats > 15 || !out) return -1;
    CS2Map map{};
    if (load_map_file("/assets/de_dust2.cs2map", &map)) return -2;
    int bad = 0;
    #pragma omp parallel for reduction(+:bad)
    for (int b=0;b<n;++b) {
        const auto& env = states[b];
        if (env.num_players != seats*2 || (env.controlled_idx!=0 && env.controlled_idx!=seats)) {
            ++bad;
            continue;
        }
        for (int s=0;s<seats;++s) {
            int j = env.controlled_idx+s;
            const auto& p = env.players[j];
            CS2V3 f,r,u;
            cs2_angle_vectors(p.yaw+.9f*p.aim_punch_yaw,p.pitch+.9f*p.aim_punch_pitch,&f,&r,&u);
            CS2V3 eye = cs2_eye_pos(&p);
            int nearest = cs2_nearest_enemy(&env,j,nullptr);
            int slots = dm_ffa ? 2*seats : seats;
            for (int k=0;k<slots;++k) {
                int idx = dm_ffa ? k : seats-env.controlled_idx+k;
                if (idx == j) continue;
                const auto& q = env.players[idx];
                if (!q.alive) continue;
                auto at = cs2_eye_pos(&q), d = v3_sub(at,eye);
                float z = v3_dot(d,f), x = v3_dot(d,r), y = -v3_dot(d,u);
                float uv[2];
                if (!dm_project(p,x,y,z,uv) || !cs2_has_los(&env,&map,eye,at)) continue;
                float* label = out + ((b*seats+s)*slots+k)*4;
                label[0] = uv[0];
                label[1] = uv[1];
                label[2] = z;
                label[3] = float(nearest==idx);
            }
        }
    }
    unmap_whole(map.file_buf,map.file_size);
    return bad;
}
