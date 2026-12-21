// Same post-tick state layout on the GPU, native bot worker and offline decoder.
#pragma once
#ifdef __CUDACC__
__host__ __device__
#endif
static inline void sound_snapshot(const CS2EnvState& e, float* actors, float* effects) {
    float* bomb=effects+16*6;
    if (e.bomb_planted) {
        memcpy(bomb,e.bomb_pos,3*sizeof(float));
        bomb[3]=1; bomb[4]=e.bomb_timer;
    }
    for (int j=0;j<8;++j) {
        auto& g=e.grenades[j];
        if (!g.active) continue;
        float* r=effects+6*j;
        memcpy(r,g.pos,3*sizeof(float)); r[3]=g.type; r[4]=g.bounces;
    }
    for (int j=0;j<4;++j) {
        auto& s=e.smokes[j];
        auto& f=e.fires[j];
        float* r=effects+6*(8+j);
        if (s.active) {memcpy(r,s.pos,3*sizeof(float)); r[3]=3; r[4]=s.ttl;}
        r+=24;
        if (f.active) {memcpy(r,f.pos,3*sizeof(float)); r[3]=4; r[4]=f.ttl;}
    }
    for (int j=0;j<e.num_players;++j) {
        auto& p=e.players[j];
        auto r=actors+j*16;
        for (int q=0;q<3;++q) r[q]=p.pos[q];
        r[3]=p.yaw; r[4]=p.pitch; r[5]=p.duck_amount; r[6]=p.team+2;
        r[7]=p.alive ? p.hp : 0; r[8]=!(p.flags&CS2_FL_ONGROUND);
        if (p.flags&CS2_FL_DEFUSING) bomb[5]=1;
        r[9]=p.weapon_id; r[10]=p.clip; r[11]=p.deaths;
        r[12]=(p.flags&(CS2_FL_PLANTING|CS2_FL_DEFUSING)) ? 0.f : p.reload_timer;
        r[13]=p.scoped; r[14]=p.muzzle_ttl; r[15]=p.fire_cooldown;
    }
}

constexpr int SOUND_TICK = 30*16 + 17*6;
