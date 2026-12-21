"""One-GPU parity checks for packed training, dynamic LR and graph replay."""
import json
import time

import torch

from .fast import capture
from .motion import Motion
from .wsd_data import FRAMES, Pack, layout
from .wsd_motion import FusedMotion
from .wsd_step import Objective, Trainer, boundaries, denominators


def micros(fn, repeats=300):
    def block():
        for _ in range(10):
            fn()
    block()
    replay = capture(block)
    replay()
    torch.cuda.synchronize()
    start = time.monotonic()
    for _ in range(repeats):
        replay()
    torch.cuda.synchronize()
    return (time.monotonic()-start)*1e6/(10*repeats)


def inputs(lengths):
    pack = Pack('test', [(None, (0, 0, n)) for n in lengths], sum(lengths))
    ends = torch.tensor([4*x for x in layout(pack)]+[pack.frames], device='cuda', dtype=torch.int32)
    return pack, ends


def check():
    torch.manual_seed(61)
    flow = torch.randn(FRAMES, 440, device='cuda')
    ref = flow.clone()
    pos = torch.empty(FRAMES, dtype=torch.int32, device='cuda')
    live = torch.empty(FRAMES, dtype=torch.bool, device='cuda')
    rows = torch.arange(FRAMES, device='cuda', dtype=torch.int32)

    def reference():
        starts = ends[:-1]//4
        first = starts[torch.searchsorted(starts, rows, right=True)-1]
        ref.masked_fill_((first == rows)[:, None], 0.)
        return rows-first, rows < ends[-1]

    def fused():
        boundaries(flow, ends, pos, live)

    for lengths in ([], [FRAMES], [1]*16, [74, 251, 589]):
        pack, ends = inputs(lengths)
        flow.normal_()
        ref.copy_(flow)
        expected = reference()
        fused()
        torch.testing.assert_close((pos, live), expected)
        torch.testing.assert_close(flow, ref)
    print(json.dumps(dict(torch_us=micros(reference), triton_us=micros(fused))))

    module = Objective().cuda()
    p = torch.randn(FRAMES, 300, 384, device='cuda', dtype=torch.bfloat16)
    a = torch.zeros(FRAMES, 4, 11, device='cuda')
    parts = [((p, flow, a), pack)]
    counts = denominators(parts, False)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = module(p, flow, a, ends, counts)
        separate = 0.
        offsets = layout(pack)
        for i, j in zip(offsets, offsets[1:len(lengths)+1]):
            h = module.net.features(p[i:j][None], flow[i:j][None])[0][0]
            valid = torch.ones(j-i, 4, dtype=torch.bool, device='cuda')
            separate += module.net.chunk.loss(h, a[i:j, :, :2], a[i:j].long(), valid, counts=counts)
    torch.testing.assert_close(out, separate, rtol=.005, atol=.0002)
    out.backward()
    assert all(x.grad.isfinite().all() for x in module.parameters())
    print(json.dumps(dict(packed=out.item(), separate=separate.item())))

    trainer = Trainer(0, .01, True)
    for _ in range(13):
        trainer.update(parts*4, counts*4, .0002)
    weight = trainer.net.chunk.net[-1].weight
    prev = weight.detach().clone()
    trainer.update(parts*4, counts*4, 0.)
    assert torch.equal(prev, weight)
    trainer.update(parts*4, counts*4, .0002)
    assert not torch.equal(prev, weight)
    assert int(trainer.opt.state[weight]['step']) == 15
    print(json.dumps(dict(graph_lr_changed=True)))

    rgb = torch.randint(0, 256, (65, 240, 320, 3), device='cuda', dtype=torch.uint8)
    standard = Motion('cuda', grid=True)
    fast = FusedMotion('cuda', grid=True)
    torch.testing.assert_close(fast.clip(rgb), standard.clip(rgb), rtol=1e-4, atol=1e-4)
    print(json.dumps(dict(motion_us=micros(lambda: standard.clip(rgb), 30),
                          fused_us=micros(lambda: fast.clip(rgb), 30))))


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        check()
