// Bridge a rendered scene to the simulator's ordinary duel reset. Copy recorded
// values only where the demo schema supplies them. The native reset owns RNG,
// movement defaults, opponent controller state and episode clocks.
#include "engine/types.h"
#include <algorithm>
#include <cstring>

extern "C" int handover(CS2EnvState* dst, const CS2EnvState* src, const int32_t* meta,
                        int n, int bytes) {
    if (bytes != sizeof(CS2EnvState)) return -1;
    for (int i = 0; i < n; ++i) {
        auto& e = dst[i];
        const auto& s = src[i];
        if (e.num_players != 2 || e.tick || s.num_players != 10 ||
            s.controlled_idx < 0 || s.controlled_idx >= 10) return -2;
        int other = -1;
        for (int j = 0; j < 10; ++j) {
            if (s.players[j].alive && j != s.controlled_idx) {
                if (other != -1) return -3;
                other = j;
            }
        }
        if (other == -1 || s.players[other].team == s.players[s.controlled_idx].team) return -4;
        for (int k = 0; k < 2; ++k) {
            int j = k ? other : s.controlled_idx;
            const auto& a = s.players[j];
            const int32_t* h = meta + (i*10+j)*11;
            if (!a.alive || a.weapon_id > CS2_WPN_DECOY || h[6] != a.weapon_id) return -5;
            auto& p = e.players[k];
            std::copy_n(a.pos, 3, p.pos);
            std::copy_n(a.vel, 3, p.vel);
            p.yaw = a.yaw;
            p.pitch = a.pitch;
            p.duck_amount = a.duck_amount;
            p.ducked = a.duck_amount > 0.9f;
            p.flags = a.flags;
            p.hp = a.hp;
            p.team = a.team;
            p.weapon_id = a.weapon_id;
            p.scoped = h[7] == 1;
            p.draw_timer = a.draw_timer;
            p.reload_timer = a.reload_timer;
            p.fire_cooldown = a.fire_cooldown;
            p.anim_phase = a.anim_phase;
            if (h[0] >= 0) p.armor = h[0];
            if (h[1] >= 0) p.money = h[1];
            if (h[2] >= 0) p.clip = h[2];
            if (!k && h[4] > 0) e.round_ticks_left = h[4]*64;
        }
        std::memcpy(e.smokes, s.smokes, sizeof(e.smokes));
    }
    return 0;
}
