"""Instrument only the temporary training renderer. Leave RGB and the game state untouched."""
from pathlib import Path

path = Path('src/renderer/wavefront.cu')
src = path.read_text()

def edit(a,b,n=2):
    global src
    if src.count(a)!=n:
        raise RuntimeError(f'unexpected wavefront code for {a}')
    src=src.replace(a,b)

edit('#include "renderer/common.cuh"', '''#include "renderer/common.cuh"
} // close anonymous namespace
#include "/code/model6/perception.cuh"
namespace {''',1)
edit('float depth0 = kDepthMiss;', '''float depth0 = kDepthMiss;
    unsigned label = 0;
    float transmission = 1.f-C.blind;''')
edit('const PlayerXf& X = PL[ph.player];','''const PlayerXf& X = PL[ph.player];
                if (ph.part <= kPartBody && ph.player < 10) {
                    // Rank visible body pixels by distance from an approximate eye point.
                    const float3 dv = pos - (X.pos + f3(0.f,0.f,64.f * X.zs));
                    unsigned r = (unsigned)fminf(4095.f,16.f*sqrtf(dot(dv,dv)));
                    label = (r << 4) | (ph.player+1);
                }''')
edit('col = bc * a + col * (1.f - a);','''transmission *= 1.f-a;
                col = bc * a + col * (1.f - a);''')
edit('col = s + col * T;', 'transmission *= T; col = s + col * T;')
edit('R = (uint8_t)lrintf(R * keep);','transmission *= keep; R = (uint8_t)lrintf(R * keep);')
edit('uint8_t* dst = rgb_out + pix * 3;', '''if (target_pixels && pix < target_capacity) {
        unsigned z = (unsigned)fminf(65535.f, fmaxf(1.f, depth+.5f));
        target_pixels[pix] = label && transmission >= .5f ? label | (z << 16) : 0;
    }
    uint8_t* dst = rgb_out + pix * 3;''')
path.write_text(src)
