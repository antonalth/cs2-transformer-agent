"""Matched Model6.1 action decoders. One observation advances four 64 Hz ticks."""
import torch
from torch import nn
import torch.nn.functional as F

from .loop import controls
from .plan import Planner, HORIZON, STRIDE
from .policy import bins
from .teacher import Chunk

ARMS = ('A', 'B', 'C', 'D')


def examples(actions, lengths):
    """Previous control and remaining ticks for each frame, never across a POV boundary."""
    if sum(lengths) != len(actions) or min(lengths) <= 0:
        raise ValueError('inconsistent clip lengths')
    previous = actions[:, -1].roll(1, 0)
    remaining = torch.empty(len(actions), dtype=torch.long, device=actions.device)
    offset = 0
    for length in lengths:
        previous[offset].zero_()
        remaining[offset:offset+length] = torch.arange(length, 0, -1, device=actions.device)
        offset += length
    return previous, remaining


def targets(data, index):
    offset = torch.arange(HORIZON, device=index.device)
    valid = offset < STRIDE * data['remaining'][index, None]
    ids = index[:, None]*STRIDE + offset
    y = data['actions'].flatten(0, 1)[ids.masked_fill(~valid, 0)]
    return y.masked_fill(~valid[..., None], 0.), valid


class Parallel(Chunk):
    def __init__(self, width):
        super().__init__(width)
        self.net[-1] = nn.Linear(width, HORIZON*15)

    def forward(self, h):
        return self.net(h).float().unflatten(-1, (HORIZON, 15)).split((2, 3, 3, 7), -1)


class ContinuousPlanner(Planner):
    """Same causal decoder as D, with real-valued mouse inputs and outputs."""
    def __init__(self, context, width):
        super().__init__(context, width)
        self.codes = nn.Embedding(8, width)
        self.offsets = torch.tensor([0, 4])
        self.mouse = nn.Linear(2, width, bias=False)
        self.x = nn.Linear(width, 1)
        self.horizontal = nn.Linear(1, width, bias=False)
        self.y = nn.Linear(width, 1)

    def hidden(self, summary, before):
        axes = self.codes(before[..., 2:4].long()+self.offsets).sum(-2)
        xy = before[..., :2].float()
        code = .25*axes + self.mouse(xy.sign()*xy.abs().log1p())
        x = code + self.keys(before[..., 4:].float()) + self.position[:before.size(1)]
        return self.layers(x + summary[:, None])

    def heads(self, h, target=None, rule='median', temperature=1.):
        a, b = self.move(h).chunk(2, -1)
        axes = (torch.stack((a.argmax(-1), b.argmax(-1)), -1) if target is None
                else target[..., 2:4].long())
        h = h + .25*self.choice(4*axes[..., 0]+axes[..., 1])
        logits = self.buttons(h)
        flags = (logits > 0).float() if target is None else target[..., 4:]
        h = h + self.flags(flags.float())
        dx = self.x(h).float()
        x = dx.clamp(-30, 30) if target is None else target[..., :1]
        dy = self.y(h + .25*self.horizontal(x)).float()
        xy = torch.cat((dx, dy), -1)
        if target is not None:
            return xy, a, b, logits
        return torch.cat((xy.clamp(-30, 30), axes, flags), -1)


def make(arm, width=512, decoder=192):
    if arm not in ARMS:
        raise ValueError(arm)
    return dict(A=Chunk, B=Parallel, C=lambda w: ContinuousPlanner(w, decoder),
                D=lambda w: Planner(w, decoder))[arm](width)


def categorical(actions):
    return torch.cat((bins(actions[..., :2]), actions[..., 2:].long()), -1)


def objective(head, h, prior, target, valid):
    if type(head) is Chunk:
        y = target[:, :STRIDE]
        return head.loss(h, y[..., :2], y.long(), valid[:, :STRIDE])
    if isinstance(head, Parallel):
        outputs = head(h)
    else:
        sequence = torch.cat((prior[:, None], target), 1)
        if not isinstance(head, ContinuousPlanner):
            sequence = categorical(sequence)
        z = head.hidden(head.context(h), sequence[:, :-1])
        outputs = head.heads(z, sequence[:, 1:])

    def ce(logits, y):
        y = y.long()
        use = valid & (y < logits.size(-1))
        return F.cross_entropy(logits.float().transpose(1, 2), y.masked_fill(~use, -1),
                               ignore_index=-1, reduction='sum') / use.sum().clamp_min(1)

    count = valid.sum().clamp_min(1)
    if len(outputs) == 5:
        dx, dy, a, b, flags = outputs
        loss = ce(dx, sequence[:, 1:, 0]) + ce(dy, sequence[:, 1:, 1])
    else:
        xy, a, b, flags = outputs
        error = F.smooth_l1_loss(xy, target[..., :2], reduction='none', beta=.25)
        loss = (error.sum(-1)*valid).sum()/count
        # Compare signed cumulative displacements over complete 62.5, 125 and 250 ms horizons.
        sums = ((xy-target[..., :2])*valid[..., None]).cumsum(1)
        for n in (4, 8, 16):
            use = valid[:, n-1]
            loss = loss + (.5/3)*(sums[:, n-1].abs().sum(-1)*use).sum()/(n*use.sum().clamp_min(1))
    buttons = F.binary_cross_entropy_with_logits(flags.float(), target[..., 4:], reduction='none')
    return loss + ce(a, target[..., 2]) + ce(b, target[..., 3]) + (buttons.mean(-1)*valid).sum()/count


class Rollout:
    """Always self-feed. The prior is the last executed action, never a human label."""
    def __init__(self, head, lanes, device, commit=0, sample=False):
        self.head = head
        self.ar = isinstance(head, Planner)
        if commit not in (0, 8) or commit and not self.ar:
            raise ValueError('invalid prefix')
        self.discrete = self.ar and not isinstance(head, ContinuousPlanner)
        if sample and not self.discrete:
            raise ValueError('sampling requires categorical controls')
        self.sample = sample
        dtype = torch.long if self.discrete else torch.float32
        self.last = torch.zeros(lanes, 11, dtype=dtype, device=device)
        self.prefix = self.last[:, None].repeat(1, commit, 1)
        self.idle = self.last[:1].clone()
        if self.discrete:
            self.idle[:, :2] = 16

    def __call__(self, h, reset, full=False):
        if not self.ar:
            plan = self.head.predict(h)
            return plan if full else plan[:, :STRIDE].contiguous()
        last = torch.where(reset[:, None], self.idle, self.last)
        prefix = torch.where(reset[:, None, None], self.idle, self.prefix)
        plan = self.head.generate(h, last, prefix, rule='sample' if self.sample else 'median',
                                  temperature=.8 if self.sample else 1.)
        self.last.copy_(plan[:, STRIDE-1])
        if self.prefix.size(1):
            self.prefix.copy_(plan[:, STRIDE:STRIDE+self.prefix.size(1)])
        action = plan if full else plan[:, :STRIDE].contiguous()
        return controls(action, True) if self.discrete else action
