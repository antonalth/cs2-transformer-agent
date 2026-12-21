"""Private 30-player ABI. Never load a ten-player engine into this build."""
from pathlib import Path
import sys


def replace(path, old, new):
    p = Path('src') / path
    src = p.read_text()
    if src.count(old) != 1:
        raise ValueError(f'expected one site in {path} for {old!r}')
    p.write_text(src.replace(old, new))


replace('engine/types.h', '#define CS2_MAX_PLAYERS          10', '#define CS2_MAX_PLAYERS          30')
# Replay data has ten slots. Live play uses the larger type, including every POV.
replace('model6/render.cu', 'CS2_MAX_PLAYERS == 10', 'CS2_MAX_PLAYERS == 30')
# Warp lanes 12..21 are also used for lighting. Run the visibility pass
# independently so that players 10..19 cannot silently disappear.
replace('renderer/wavefront.cu', '} else if (lane >= 2 && lane < 2 + CS2_MAX_PLAYERS) {',
        '}\n    if (lane >= 2 && lane < 2 + CS2_MAX_PLAYERS) {')
# Deathmatch owns the clock and respawns, including a complete team wipe.
replace('game/tick.cuh', '    env->round_ticks_left--;', '''    env->round_ticks_left--;
    if (env->mode == 5) { env->done = env->round_ticks_left <= 0; return; }''')
# Keep the exact layout of the installed 30-slot renderer. Only the private
# simulator uses this formerly unused two-byte field, and only during DM.
replace('engine/types.h', 'uint16_t pad1;\n\n    CS2Grenade',
        'uint16_t dm_reaction_ticks;\n\n    CS2Grenade')
replace('game/bots.cuh', '    if (env->mode != 0 && env->mode != 4) return 12;',
        '''    if (env->mode == 5 && env->players[i].is_bot && env->dm_reaction_ticks)
        return env->dm_reaction_ticks;
    if (env->mode != 0 && env->mode != 4) return 12;''')

if '--ffa' in sys.argv:
    # FFA-only library. The team byte is cosmetic in this mode. Keep the
    # pinned renderer ABI and use one padding byte for evaluation attribution.
    replace('game/grenades.cuh', 'j == i || !q->alive || q->team == p->team',
            'j == i || !q->alive || (env->mode != 5 && q->team == p->team)')
    replace('game/grenades.cuh', 'if (vi != owner && v->team == a->team)',
            'if (env->mode != 5 && vi != owner && v->team == a->team)')
    replace('game/combat.cuh', '!v->alive || v->team == p->team',
            '!v->alive || (env->mode != 5 && v->team == p->team)')
    replace('game/movement.cuh', 'if (env->no_solid_teammates && self_team',
            'if (env->mode != 5 && env->no_solid_teammates && self_team')
    for path, author in [('game/combat.cuh', 'ai'), ('game/grenades.cuh', 'owner')]:
        replace(path, 'v->deaths++;', f'v->deaths++; v->pad_vis6 = uint8_t({author}+1);')
    # 1..30 identify participants. 31 is reserved for a death from falling.
    replace('game/movement.cuh', 'p->deaths++;', 'p->deaths++; p->pad_vis6 = 31;')
