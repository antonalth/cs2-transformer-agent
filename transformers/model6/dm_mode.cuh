#pragma once
// Shared by the CPU density sweep and CUDA training. Zero spacing is the
// original map-wide sampler, including its RNG consumption.
#include "game/sim.cuh"

#ifdef M6_FFA
constexpr bool dm_ffa = true;
#else
constexpr bool dm_ffa = false;
#endif

// Match the 320x240 renderer. The tangent values are tan(horizontal FOV / 2).
// Use the same projection for live contact metrics and supervised eye labels.
CS2_FN bool dm_project(const CS2PlayerState& p, float x, float y, float z, float* uv=nullptr) {
    if (z <= 0.f) return false;
    float tangent = 1.f;
    bool lens = false;
    if (p.scoped) {
        int w = p.weapon_id;
        if (w == CS2_WPN_AUG || w == CS2_WPN_SG553) tangent = .414213562f;
        if (w == CS2_WPN_AWP || w == CS2_WPN_SSG08 || w == CS2_WPN_G3SG1 || w == CS2_WPN_SCAR20) {
            lens = true;
            tangent = p.scoped == 2 ? (w == CS2_WPN_AWP ? .087488664f : .131652498f) : .363970234f;
        }
    }
    float scale = 160.f / (z*tangent);
    x *= scale;
    y *= scale;
    if (fabsf(x) >= 160.f || fabsf(y) >= 120.f || (lens && x*x + y*y >= 119.f*119.f)) return false;
    if (uv) { uv[0] = 160.f + x; uv[1] = 120.f + y; }
    return true;
}

CS2_FN bool dm_visible(const CS2EnvState& e, int j, const CS2Map& map) {
    auto& p = e.players[j];
    CS2V3 f,r,u;
    cs2_angle_vectors(p.yaw+.9f*p.aim_punch_yaw,p.pitch+.9f*p.aim_punch_pitch,&f,&r,&u);
    CS2V3 eye = cs2_eye_pos(&p);
    for (int k=0;k<e.num_players;++k) {
        auto& q = e.players[k];
        if (!q.alive || k == j || (!dm_ffa && p.team == q.team)) continue;
        auto at = cs2_eye_pos(&q), d = v3_sub(at,eye);
        float z = v3_dot(d,f);
        if (dm_project(p,v3_dot(d,r),-v3_dot(d,u),z) &&
                cs2_has_los(&e,&map,eye,at)) return true;
    }
    return false;
}

// Prefer a clear floor point out of direct sight. A band around the desired
// spacing keeps the sampler from simply putting everyone at the map edges.
// Rank fallbacks when the band is full. Never change the recorded camera yaw.
CS2_FN void dm_spawn(CS2EnvState& e, int j, const CS2Map& map, const float* points,
                     int num, const int* gear, int ng, int spacing, bool solo=false) {
    int half = e.num_players/2;
    int side = dm_ffa ? j%2 : j/half;
    float pos[3]{}, yaw = 0.f, best = -1.e10f;
    for (int attempt=0;attempt<48;++attempt) {
        auto q = points + 4*(cs2_rng_u32(&e.rng_state)%num);
        float candidate[3] = {q[0], q[1], q[2]};
        if (spacing && !cs2_snap_to_floor(&map, candidate, 90.f)) continue;
        float nearest = 1.e9f, enemy = 1.e9f;
        for (int k=0;k<e.num_players;++k) {
            if (k==j || !e.players[k].alive) continue;
            auto d = v3_sub(v3_ld(candidate), v3_ld(e.players[k].pos));
            float d2 = v3_dot(d,d);
            nearest = fminf(nearest,d2);
            if (dm_ffa || e.players[k].team != side) enemy = fminf(enemy,d2);
        }
        if (nearest < 48*48) continue;
        if (!spacing && (nearest <= best || !cs2_snap_to_floor(&map, candidate, 90.f))) continue;
        if (cs2_player_overlaps(&map, v3_ld(candidate), CS2_PLAYER_STAND_H)) continue;
        float score = nearest;
        bool good = nearest >= 220.f*220.f;
        if (spacing) {
            auto eye = v3(candidate[0],candidate[1],candidate[2]+CS2_EYE_STAND_Z);
            bool exposed = false;
            for (int k=0;k<e.num_players;++k) {
                auto& p = e.players[k];
                if (p.alive && (dm_ffa || p.team != side) && cs2_has_los(&e,&map,eye,cs2_eye_pos(&p))) {
                    exposed = true;
                    break;
                }
            }
            float distance = enemy == 1.e9f ? float(spacing) : sqrtf(enemy);
            float error = fabsf(distance - spacing);
            float crowd = fmaxf(0.f, 220.f - sqrtf(nearest));
            score = -error - 3.f*crowd - (exposed ? 8000.f : 0.f);
            if (score <= best) continue;
            good = !exposed && crowd == 0.f && error <= .35f*spacing;
        }
        for (int k=0;k<3;++k) pos[k] = candidate[k];
        best = score; yaw = q[3];
        if (good) break;
    }
    if (best == -1.e10f)
        cs2_spawn_point(&map,side,j%5,cs2_hash_u32(e.tick),&e.rng_state,pos,&yaw);
    auto g = gear + 3*(side*ng+cs2_rng_u32(&e.rng_state)%ng);
    auto& p = e.players[j];
    bool bot = solo ? j != e.controlled_idx : j/half != e.controlled_idx/half;
    cs2_spawn_player(&p, side, pos, yaw, g[2], bot);
    p.flags |= CS2_FL_ONGROUND;
    p.armor = g[0]; p.money = g[1]; p.has_helmet = 0;
}

CS2_FN void dm_respawn(CS2EnvState& e, const CS2Map& map, int seats, const float* points,
                       int num, const int* gear, int ng, int spacing, int reaction, bool solo=false) {
    if (e.done) return;
    if (!e.tick && e.mode!=5) {
        e.controlled_idx = (e.controlled_idx/5)*seats;
        e.mode = 5; e.num_players = 2*seats;
        // Rotate the agent's slot without consuming any spawn RNG.
        if (solo) e.controlled_idx = cs2_hash_u32(e.ep_count ^ 0x7ef441u)%e.num_players;
        e.dm_reaction_ticks = reaction;
        e.round_ticks_left = e.max_ticks = 60*CS2_TICK_RATE;
        for (int j=0;j<e.num_players;++j) e.players[j].alive = 0;
    }
    // Alternate sides for simultaneous spawns. Do not privilege one team
    // with an empty map every reset. Preserve slot order in the legacy mode.
    for (int s=0;s<e.num_players;++s) {
        int j = spacing ? s/2 + seats*((s+e.ep_count)%2) : s;
        if (!e.players[j].alive) dm_spawn(e,j,map,points,num,gear,ng,spacing,solo);
    }
}
