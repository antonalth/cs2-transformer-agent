// Start the existing one-player cs2.c free-roam mode at the recorded pose.
// The only motion estimate comes from the previous demo frame.
#include "engine/types.h"
#include <algorithm>
extern "C" int executor_start(CS2EnvState* env, const float* poses, int n, int bytes) {
    if (sizeof(CS2EnvState) != static_cast<unsigned>(bytes)) return 1;
    for (int i=0; i<n; ++i) {
        auto& e = env[i];
        if (e.mode!=3 || e.tick || e.num_players!=1 || e.controlled_idx) return 2;
        auto& p = e.players[0];
        const float* prev = poses+18*i;
        const float* now = prev+9;
        if (now[7]<=0 || now[8]!=0 || now[6]!=prev[6]) return 3;
        std::copy_n(now,3,p.pos);
        for (int j=0; j<2; ++j) p.vel[j] = 16.f*(now[j]-prev[j]);
        p.vel[2] = 0.f;
        p.yaw = now[3];
        p.pitch = now[4];
        p.duck_amount = now[5];
        p.ducked = now[5]>.9f;
        p.team = int(now[6])-2;
        p.hp = int(now[7]);
        p.flags = CS2_FL_ONGROUND;
    }
    return 0;
}
