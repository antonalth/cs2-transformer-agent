// Build against the same temporary simulator tree used for the 30-player libraries.
#include "dm_mode.cuh"
#include <cassert>
#include <cstdio>

int main() {
    CS2Map map = build_test_map();
    CS2EnvState env{};
    env.num_players = 1;
    auto& p = env.players[0];
    p.pos[2] = 4;
    p.hp = 100;
    p.alive = 1;
    auto step = [&](uint32_t buttons) {
        CS2Action a{};
        a.buttons = buttons;
        cs2_player_weapon_logic(&env,0,&a,&map);
    };
    auto press = [&]() {
        step(0);
        step(CS2_BTN_ATTACK2);
    };
    for (int id : {CS2_WPN_AWP, CS2_WPN_SSG08, CS2_WPN_SCAR20, CS2_WPN_G3SG1}) {
        cs2_give_weapon(&p,id);
        press();
        assert(p.scoped == 1);
        for (int k=0;k<4;++k) step(CS2_BTN_ATTACK2);
        assert(p.scoped == 1);
        assert(dm_project(p, .1f, 0.f, 1.f));
        press();
        assert(p.scoped == 2);
        assert(!dm_project(p, .1f, 0.f, 1.f));
        float uv[2]{};
        assert(dm_project(p, .05f, 0.f, 1.f, uv));
        assert(fabsf(uv[0] - (id==CS2_WPN_AWP ? 251.44f : 220.77f)) < .1f);
        press();
        assert(p.scoped == 0);
        if (id!=CS2_WPN_AWP && id!=CS2_WPN_SSG08) continue;
        press();
        press();
        step(CS2_BTN_ATTACK);
        assert(!p.scoped && p.fire_cooldown>0);
        for(int i=0;i<100 && !p.scoped;++i) step(0);
        assert(p.scoped == 2);
        step(CS2_BTN_ATTACK);
        step(CS2_BTN_RELOAD);
        assert(!p.scoped && p.reload_timer>0);
        for(int i=0;i<260;++i) step(0);
        assert(!p.scoped);
    }
    for (int id : {CS2_WPN_AUG, CS2_WPN_SG553}) {
        cs2_give_weapon(&p,id);
        press(); assert(p.scoped == 1);
        press(); assert(!p.scoped);
    }
    cs2_give_weapon(&p,CS2_WPN_AK47);
    press(); assert(!p.scoped);
    puts("Scoped weapon and projection tests passed.");
}
