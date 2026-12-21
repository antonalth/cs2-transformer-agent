"""One fixed CUDA graph with dynamically packed 16 Hz POVs and 64 Hz controls."""
from dataclasses import replace

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import triton
import triton.language as tl

from .fast import capture
from .student_model import Student
from .wsd_data import FRAMES, MAX_CLIPS, WORLD, layout


@triton.jit
def _boundaries(FLOW, ENDS, POS, LIVE, N: tl.constexpr, DIM: tl.constexpr):
    # A single pass instead of materializing a [frames, clips] comparison,
    # gathering offsets and separately masking flow on each discontinuity.
    i = tl.program_id(0)
    k = tl.arange(0, 32)
    starts = tl.load(ENDS+k, k < N, other=0) // 4
    first = tl.max(tl.where(starts <= i, starts, 0), 0)
    tl.store(POS+i, i-first)
    tl.store(LIVE+i, i < tl.load(ENDS+N))
    if first == i:
        j = tl.arange(0, 512)
        tl.store(FLOW+i*DIM+j, 0., j < DIM)


def boundaries(flow, ends, pos, live):
    _boundaries[(FRAMES,)](flow, ends, pos, live, MAX_CLIPS+2, flow.size(-1), num_warps=1)


class Objective(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Student(1)
        self.net.c = replace(self.net.c, context=FRAMES)

    def forward(self, patches, flow, actions, ends, counts):
        pos = torch.empty((1, FRAMES), dtype=torch.int32, device=flow.device)
        live = torch.empty(FRAMES, dtype=torch.bool, device=flow.device)
        boundaries(flow, ends, pos, live)
        h = self.net.observe(patches[None], None, None, motion=flow[None], packed=(ends[:-1], pos))
        return self.net.chunk.loss(h[0], actions[..., :2], actions.long(),
                                   live[:, None].expand(-1, 4), counts=counts)


def optimizer(net, lr, wd):
    decay, keep = [], []
    for name, p in net.named_parameters():
        if p.ndim <= 1 or name in ('queries', 'position', 'decision.weight'):
            keep.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW([dict(params=decay, weight_decay=wd),
                              dict(params=keep, weight_decay=0.)],
                             lr=lr, betas=(.9, .95), eps=1e-8, fused=True, capturable=True)


def denominators(parts, distributed):
    counts = []
    for (_, _, actions), pack in parts:
        # Valid rows precede the suffix padding in each packed buffer.
        axes = actions[:pack.frames, :, 2:4]
        counts.append(torch.stack([actions.new_tensor(pack.frames*4),
                                   (axes[..., 0] < 3).sum(), (axes[..., 1] < 3).sum()]))
    counts = torch.stack(counts).sum(0)
    if distributed:
        dist.all_reduce(counts)
    return counts.clamp_min_(1)


class Trainer:
    def __init__(self, rank, wd, sweep, graph=True):
        self.distributed = not sweep
        module = Objective().cuda()
        self.net = module.net
        self.model = (DDP(module, device_ids=[rank], static_graph=True, broadcast_buffers=False,
                          gradient_as_bucket_view=True) if self.distributed else module)
        self.lr = torch.zeros((), device='cuda')
        self.opt = optimizer(self.net, self.lr, wd)
        self.ends = torch.empty((WORLD if sweep else 1, MAX_CLIPS+3), dtype=torch.int32, device='cuda')
        self.counts = torch.empty(3, device='cuda')
        self.graph = graph
        self.calls = 0
        self.replay = None

    def state(self):
        return dict(policy=self.net.state_dict(), optimizer=self.opt.state_dict())

    def restore(self, state):
        if self.replay is not None:
            raise RuntimeError('load before capturing CUDA graphs')
        self.net.load_state_dict(state['policy'])
        self.opt.load_state_dict(state['optimizer'])
        # Optimizer.load_state_dict may replace scalar tensors, including device.
        for group in self.opt.param_groups:
            group['lr'] = self.lr

    def update(self, parts, counts, lr):
        self.lr.fill_(lr)
        self.counts.copy_(counts)
        offsets = [[4*x for x in layout(pack)] + [pack.frames] for _, pack in parts]
        self.ends.copy_(torch.tensor(offsets, dtype=torch.int32, device='cuda'))
        # All data buffers live at fixed addresses owned by the vision stream.
        def step():
            self.opt.zero_grad(set_to_none=True)
            total = self.lr.new_zeros(())
            for i, (data, _) in enumerate(parts):
                with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                    loss = self.model(*data, self.ends[i], self.counts)
                (loss * (WORLD if self.distributed else 1)).backward()
                total.add_(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
            self.opt.step()
            return torch.stack((total, norm))

        if self.calls == 12 and self.graph:
            self.replay = capture(step)
        self.calls += 1
        return (self.replay or step)().clone()

    @torch.no_grad()
    def verify(self, steps):
        if int(self.opt.state[next(self.net.parameters())]['step']) != steps:
            raise RuntimeError('optimizer counter mismatch')
        weights = torch.nn.utils.parameters_to_vector(self.net.parameters())
        ref = weights.clone()
        if self.distributed:
            dist.broadcast(ref, src=0)
        error = (weights-ref).abs().max()
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
        if error.item() != 0:
            raise RuntimeError(f'nonfinite or unsynchronized parameters {error.item()}')
        return float(error)
