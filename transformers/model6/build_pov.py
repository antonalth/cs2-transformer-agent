"""Inject the optional fallback into the verified temporary source tree only."""

import sys
from pathlib import Path


def replace(path, before, after, count=1):
    path = Path('src') / path
    src = path.read_text()
    if src.count(before) != count:
        raise RuntimeError(f'unexpected renderer version in {path}')
    path.write_text(src.replace(before, after))


common = 'renderer/common.cuh'
replace(common, 'float  cp, sp;', 'float stride; float cp, sp;')
replace(
    common,
    'X.team = p.team;',
    '''X.team = p.team;
    X.stride = fminf(1.f,  sqrtf(p.vel[0]*p.vel[0]+p.vel[1]*p.vel[1])/150.f)
             * sinf(env->tick * .134f + j * 2.4f);''',
)
replace(common, 'ph.nl = nl; ph.tri = -1;', 'ph.nl = nl; ph.tri = -1; ph.pl = lo + rd * tl;')
replace(common, '/* body-local ray:', '#include "/code/model6/pov_players.cuh"\n/* body-local ray:')
replace(
    common, 'float tl = capsule_player_hit(X, lo, rd, part, nl);', 'float tl = pov_hit(X, lo, rd, part, nl);'
)
replace(
    'renderer/wavefront.cu',
    'alb = capsule_player_albedo(X.team, ph.part);',
    'alb = pov_material(X.team, ph.part, ph.pl);',
    2,
)
replace(
    'model6/render.cu',
    '#include <new>',
    '''#include <new>
#include "/code/model6/pov_status.cuh"''',
)
# Reuse the pinned renderer's visual families without including its device globals.
src = Path('src', common).read_text()
families = src[
    src.index('__device__ __forceinline__ bool is_pistol_id') : src.index('/* viewmodel camera space')
]
header = Path('/code/model6/pov_status.cuh').read_text()
replace(
    'model6/render.cu',
    '#include "/code/model6/pov_status.cuh"',
    families
    + header.replace(
        'POV_FAMILY', 'wid == CS2_WPN_KNIFE ? 3 : (is_pistol_id(wid) ? 1 : (is_knife_or_util(wid) ? 2 : 0))'
    ),
)

# The default ABI has independent rows. For explicitly contiguous demo clips
# only, derive velocity causally within a clip (never read a neighboring POV).
adapter = 'model6/render.cu'
replace(adapter, 'CS2EnvState* envs, int n) {', 'CS2EnvState* envs, int n, int length) {')
replace(
    adapter,
    'p.yaw = s[3];',
    '''if (b % length && s[7] > 0) {
            const float* prev = s - stride;
            if (prev[7] > 0 && prev[6] == s[6] && row[106]-row[106-stride] == 4) {
                for (int j=0; j<2; ++j) p.vel[j] = 16.f * (s[j] - prev[j]);
            }
        }
        p.yaw = s[3];''',
)
replace(adapter, 'int m6_render_v2(', 'int m6_render_sequence(')
replace(adapter, 'int backend, cudaStream_t stream) {', 'int backend, cudaStream_t stream, int length) {')
replace(
    adapter,
    'unpack<<<n,32,0,stream>>>(scenes, envs, n);',
    'unpack<<<n,32,0,stream>>>(scenes, envs, n, length);',
)
with Path('src', adapter).open('a') as f:
    f.write(
        '''
extern "C" int m6_render_v2(CS2Map* m, const float* s, CS2EnvState* e, uint8_t* rgb,
                         int n, int w, int h, int backend, cudaStream_t stream) {
    return m6_render_sequence(m,s,e,rgb,n,w,h,backend,stream,1);
}
'''
    )

# Load the local partial pack independently of the world map. The standard
# loader validates every slot. Exclude the reserved slots before GPU upload.
viewmodel = sys.argv[1:] == ['build-viewmodel']
character = viewmodel or sys.argv[1:] == ['build-character']
if character or sys.argv[1:] == ['build-mesh']:
    pack = sys.argv[1].removeprefix('build-')
    slots = 'CS2_MDL_VM_BASE' if character else '2 * CS2_CHAR_POSES'
    if viewmodel:
        slots = 'CS2_NUM_MODELS'
    replace(
        'model6/render.cu',
        'v[9] = wid == CS2_WPN_KNIFE',
        '''v[9] = wid == CS2_WPN_AWP ? 4 : wid == CS2_WPN_AK47 ? 5 :
               wid == CS2_WPN_M4A4 ? 6 : wid == CS2_WPN_M4A1S ? 7 :
               wid == CS2_WPN_SSG08 ? 8 : wid == CS2_WPN_KNIFE''',
    )
    replace(
        adapter,
        'auto dev = new (std::nothrow) CS2Map{};',
        '''
    if (!standalone || cs2_models_load_host("/work/build/PACK_DIR/players.cs2mdl", &host.models)) {
        cs2_map_free_host(&host);
        return -4;
    }
    CS2ModelDesc body[CS2_NUM_MODELS]{};
    const auto* original = host.models.descs;
    memcpy(body, original, SLOT_COUNT * sizeof(*body));
    host.models.descs = body;
    auto dev = new (std::nothrow) CS2Map{};'''.replace(
            'PACK_DIR', pack
        ).replace(
            'SLOT_COUNT', slots
        ),
    )
    replace(
        adapter,
        'cs2_map_upload_gpu(&host, dev) : -3;',
        'cs2_map_upload_gpu(&host, dev) : -3;\n    host.models.descs = original;',
    )

if character:
    # Preserve the old entry points and add a separate per-actor item channel.
    replace(adapter, 'int n, int length) {', 'int n, int length, const int* items) {')
    replace(
        adapter,
        'p.team = s[6] == 3;',
        '''p.team = s[6] == 3;
        const int item = items ? items[b * 10 + i] : -1;
        p.weapon_id = (item >= 0 && item <= CS2_WPN_DECOY) ? item : -1;''',
    )
    replace(adapter, 'int m6_render_sequence(', 'int m6_render_items(')
    replace(
        adapter, 'cudaStream_t stream, int length) {', 'cudaStream_t stream, int length, const int* items) {'
    )
    replace(adapter, '(scenes, envs, n, length);', '(scenes, envs, n, length, items);')
    replace(
        adapter,
        'extern "C" int m6_render_v2(',
        '''
extern "C" int m6_render_sequence(CS2Map* m, const float* s, CS2EnvState* e, uint8_t* rgb,
                         int n, int w, int h, int backend, cudaStream_t stream, int length) {
    return m6_render_items(m,s,e,rgb,n,w,h,backend,stream,length,nullptr);
}
__global__ void read_items(const CS2EnvState* envs, int* items) {
    int b = blockIdx.x, i = threadIdx.x;
    items[b*10+i] = i < envs[b].num_players ? envs[b].players[i].weapon_id : -1;
}
extern "C" int m6_items(const CS2EnvState* envs, int* items, int n, cudaStream_t stream) {
    read_items<<<n,10,0,stream>>>(envs,items);
    return cudaGetLastError();
}
extern "C" int m6_render_v2(''',
    )

if viewmodel:
    # The display compositor owns the HUD. Avoid drawing a second center
    # mark or a simulator-only hit indicator. Keep native scope shading.
    replace(
        'renderer/wavefront.cu',
        '/* crosshair / hit marker (pixel-exact HUD overlay) */\n    if (C.draw_vm) {',
        '/* HUD handled by the compositor */\n    if (false) {',
        2,
    )
    # Live m6_view and replay share the wavefront renderer. This flag only
    # affects the opt-in library and can be disabled for the live ablation.
    replace('renderer/wavefront.cu', 'P.viewmodel = cfg->draw_viewmodel;', 'P.viewmodel = ::m6_show_vm;')
    replace('renderer/wavefront.cu', 'namespace {', 'static int m6_show_vm = 1;\nnamespace {')
    with Path('src/renderer/wavefront.cu').open('a') as f:
        f.write(
            '''

extern "C" void m6_set_viewmodel(int enabled) { m6_show_vm = enabled; }
extern "C" int m6_scope_levels() { return 2; }
'''
        )
    replace(common, 'P.viewmodel && !C.scoped', 'P.viewmodel && !C.scoped && wid <= CS2_WPN_DECOY')
    # Keep both the sniper overlay and camera projection in the common camera
    # setup used by the replay, team and evaluation renderers.
    replace(common, 'C.scoped = 1; fov = kScopeFov;', '''
        C.scoped = 1;
        fov = pl.scoped == 2 ? (wid == CS2_WPN_AWP ? 10.f : 15.f) : kScopeFov;
    ''')
    # 10 item IDs, zoom level 0/1/2, elapsed draw/reload/shot ms (-1 inactive).
    # Read the controlled slot from the immutable scene to avoid a thread race.
    helpers = src[
        src.index('__device__ __forceinline__ float weapon_cycle') : src.index('__device__ void setup_camera')
    ]
    replace(adapter, '__global__ void unpack(', helpers + '__global__ void unpack(')
    replace(adapter, 'items[b * 10 + i]', 'items[b * 14 + i]')
    replace(
        adapter,
        'p.hp = int(s[7]);',
        '''
        if (items && i == int(row[stride-1]) && item >= 0 && item <= CS2_WPN_DECOY) {
            const int* v = items + b*14 + 10;
            p.scoped = v[0] == 2 ? 2 : (v[0] == 1);
            p.draw_timer = v[1] < 0 ? 0.f : fmaxf(0.f, CS2_DRAW_TIME - 0.001f*v[1]);
            p.reload_timer = v[2] < 0 ? 0.f : fmaxf(0.f, weapon_reload(item) - 0.001f*v[2]);
            p.fire_cooldown = v[3] < 0 ? 0.f : fmaxf(0.f, weapon_cycle(item) - 0.001f*v[3]);
        }
        p.hp = int(s[7]);''',
    )
    replace(
        adapter,
        'items[b*10+i] =',
        '''
    if (i == envs[b].controlled_idx) {
        const auto& p = envs[b].players[i];
        int* v = items + b*14 + 10;
        v[0] = p.scoped;
        v[1] = p.draw_timer > 0 ? max(0, __float2int_rn(1000*(CS2_DRAW_TIME-p.draw_timer))) : -1;
        v[2] = p.reload_timer > 0 ? max(0, __float2int_rn(1000*(weapon_reload(p.weapon_id)-p.reload_timer))) : -1;
        v[3] = p.fire_cooldown > 0 ? max(0, __float2int_rn(1000*(weapon_cycle(p.weapon_id)-p.fire_cooldown))) : -1;
    }
    items[b*14+i] =''',
    )
    # Distinct symbols keep stale callers from passing a 10-column allocation.
    replace(adapter, 'm6_render_items(', 'm6_render_viewmodel(', 2)
    replace(adapter, 'int m6_items(', 'int m6_view_items(')
