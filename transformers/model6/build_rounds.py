"""Apply the round-only changes to a temporary copy of the verified engine."""
from pathlib import Path

path = Path('src/game/tick.cuh')
src = path.read_text()


def replace(old, new):
    global src
    if src.count(old) != 1:
        raise RuntimeError(f'unexpected pinned simulator version: {old}')
    src = src.replace(old, new)


replace('    const CS2PlayerState* ag = &env->players[env->controlled_idx];\n    if (env->mode != 3)',
        '    if (env->mode != 3)')
replace('    if (!ag->alive) env->done = 1;\n    if (env->tick >= env->max_ticks) env->done = 1;',
        '''    if (env->done && !env->round_win_reason) {
        env->round_win_reason = env->bomb_planted && env->bomb_timer <= 0.f ? 2 : 1;
    }
    // A live phase transition can extend the regulation clock. Reserve a
    // separate watchdog reason for a corrupt state, never turn it into a win.
    if (!env->done && env->tick >= env->max_ticks + (int)(CS2_BOMB_TIMER*CS2_TICK_RATE) + 1) {
        env->done = 1;
        env->round_win_reason = 6;
    }''')
replace('env->winner = cs2_mode_objective(env->mode) ? 2 : 0;',
        'env->winner = cs2_mode_objective(env->mode) ? 2 : 0; env->round_win_reason = 4;')
replace('void cs2_env_tick(CS2EnvState* env, const CS2Action* act, const CS2Map* map) {',
        'void cs2_env_tick(CS2EnvState* env, const CS2Action* act, const CS2Map* map, int seats=1) {')
replace('if (i == env->controlled_idx) a = *act;',
        '''int half = env->num_players > 1 ? env->num_players / 2 : 1;
        int slot = (i / half == env->controlled_idx / half)
            ? (i + half - env->controlled_idx) % half : half;
        if (slot < seats) a = act[slot];''')
path.write_text(src)

# Reuse the adapter's control conversion, linking the original public ABI.
adapter = Path('src/model6/loop.cu').read_text()
control = adapter[adapter.index('__device__ CS2Action convert_control'):adapter.index('// Match the 108-float')]
Path('src/model6/control.cuh').write_text(control)

# Preserve the pinned player layout. Use the spare movement byte for the
# last secondary-button state (bit 0) and the zoom to resume after a shot.
path = Path('src/engine/types.h')
src = path.read_text()
replace('uint8_t pad_mv;', 'uint8_t scope_state;')
path.write_text(src)

path = Path('src/game/combat.cuh')
src = path.read_text()
replace('    p->scoped = 0;\n}', '    p->scoped = 0; p->scope_state = 0;\n}')
replace('if (w->flags & CS2_WPNF_UNZOOM_ON_SHOT) p->scoped = 0;', '''
    if (w->flags & CS2_WPNF_UNZOOM_ON_SHOT) {
        p->scope_state = (p->scope_state & 1u) | ((p->clip > 0 ? p->scoped : 0) << 1);
        p->scoped = 0;
    }''')
path.write_text(src)

path = Path('src/game/grenades.cuh')
src = path.read_text()
replace('    if (!busy) {', '''
    if ((p->scope_state >> 1) && p->fire_cooldown <= 0.f && p->reload_timer <= 0.f) {
        p->scoped = p->scope_state >> 1;
        p->scope_state &= 1u;
    }
    if (!busy) {''')
replace('                p->scoped = 1;', '''
                // One press may span all four native ticks in a decision.
                if (!(p->scope_state & 1u) && p->reload_timer <= 0.f && p->fire_cooldown <= 0.f) {
                    int levels = (w->flags & CS2_WPNF_ZOOM2) ? 2 : 1;
                    p->scoped = p->scoped < levels ? p->scoped + 1 : 0;
                }''')
replace('            p->scoped = 0;\n            fired = 1;',
        '            p->scoped = 0; p->scope_state = 0;\n            fired = 1;')
replace('    if (btn & CS2_BTN_ATTACK) p->flags', '''
    if (p->reload_timer > 0.f) {
        p->scope_state = 0;
        p->scoped = 0;
    }
    p->scope_state = (p->scope_state & ~1u) | ((btn & CS2_BTN_ATTACK2) != 0);
    if (btn & CS2_BTN_ATTACK) p->flags''')
path.write_text(src)

path = Path('src/game/tick.cuh')
src = path.read_text()
replace('p->scoped = 0; gi->active = 0;', 'p->scoped = 0; p->scope_state = 0; gi->active = 0;')
path.write_text(src)
