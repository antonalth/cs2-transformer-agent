"""Compositing cost probe for one fixed-size display atlas."""
import triton
import triton.language as tl


@triton.jit
def composite(rgb, state, atlas, out):
    i = tl.program_id(0)
    pixel = tl.program_id(1)*512 + tl.arange(0, 512)
    pov = tl.minimum(9, tl.maximum(0, tl.load(state+i*108+107).to(tl.int32)))
    hp = tl.load(state+i*108+pov*9+7).to(tl.int32)
    side = (tl.load(state+i*108+pov*9+6) == 3).to(tl.int32)
    idx = (101*side + tl.minimum(100, tl.maximum(0, hp)))*76800 + pixel
    alpha = tl.load(atlas+4*idx+3).to(tl.float32)*(1./255.)
    for c in tl.static_range(3):
        at = (i*76800+pixel)*3+c
        x = tl.load(rgb+at).to(tl.float32)
        y = tl.load(atlas+4*idx+c).to(tl.float32)
        tl.store(out+at, x+alpha*(y-x)+.5)
