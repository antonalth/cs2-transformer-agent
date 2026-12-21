"""Adapt the verified pack compiler to the supplied partial animation export."""

from pathlib import Path


def adapt(src):
    # This export has generic first-person idles only. Keep the existing
    # foreground layer and reserve the unavailable slots for loader validation.
    start = src.index('    // ---- first-person viewmodels')
    end = src.index('    // ---- textures', start)
    src = (
        src[:start]
        + '''
    for (int i = CS2_MDL_VM_BASE; i < CS2_NUM_MODELS; ++i)
        hdr.models[i] = hdr.models[0];
'''
        + src[end:]
    )
    # Use the one-handed running cycle for the missing six knife frames.
    before = 'return {"run_n_knife", 0.0, (double)(p - CS2_POSE_RUN_KNIFE0) / CS2_RUN_KNIFE_FRAMES, 2, 0.0};'
    if src.count(before) != 1:
        raise RuntimeError('unexpected character pose layout')
    return src.replace(before, before.replace('run_n_knife', 'run_n_pistol').replace(', 2,', ', 1,'))


if __name__ == '__main__':
    Path('/tmp/characters.cpp').write_text(adapt(Path('src/tools/model_compiler.cpp').read_text()))
