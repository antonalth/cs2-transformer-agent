"""Overlapping 16-tick plans from the 16 Hz visual trunk. Actions stay at 64 Hz."""
import torch
from torch import nn
import torch.nn.functional as F

from .policy import Policy, draw
from .mouse import decode

HORIZON = 16
STRIDE = 4


def pack(targets):
    return torch.cat((torch.stack(targets[:4], -1), targets[4].long()), -1)


def neutral(shape, device):
    actions = torch.zeros((*shape, 11), dtype=torch.long, device=device)
    actions[..., :2] = 16
    return actions


def windows(actions):
    """First input is the previous tick. The last three plans have shorter valid suffixes."""
    b, t, s, d = actions.shape
    if s != STRIDE or d != 11:
        raise ValueError("expected four native controls per image")
    offsets = torch.arange(t, device=actions.device)[:, None]*s
    index = offsets + torch.arange(-1, HORIZON, device=actions.device)
    seq = actions.flatten(1, 2)[:, index.clamp(0, t*s-1)]
    seq[:, 0, 0, :2] = 16
    seq[:, 0, 0, 2:] = 0
    valid = (index[:, 1:] < t*s).expand(b, -1, -1)
    return seq[:, :, :-1], seq[:, :, 1:], valid


class DecoderLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(nn.RMSNorm(width, eps=1e-6), nn.Linear(width, 4*width),
                                nn.GELU(approximate="tanh"), nn.Linear(4*width, width))

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, -1, 64)).transpose(1, 3).unbind(2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).flatten(2))
        return x + self.ff(x)


class Planner(nn.Module):
    def __init__(self, context, width=384):
        super().__init__()
        self.context = nn.Linear(context, width)
        self.position = nn.Parameter(torch.randn(HORIZON, width)*.02)
        self.register_buffer("offsets", torch.tensor([0, 33, 66, 70]))
        self.codes = nn.Embedding(74, width)
        self.keys = nn.Linear(7, width, bias=False)
        self.layers = nn.Sequential(DecoderLayer(width), DecoderLayer(width), nn.RMSNorm(width, eps=1e-6))
        self.move = nn.Linear(width, 6)
        self.choice = nn.Embedding(16, width)
        self.buttons = nn.Linear(width, 7)
        self.flags = nn.Linear(7, width, bias=False)
        self.x = nn.Linear(width, 33)
        self.horizontal = nn.Embedding(33, width)
        self.y = nn.Linear(width, 33)

    def hidden(self, summary, before):
        code = self.codes(before[..., :4] + self.offsets).sum(-2)*.25
        x = code + self.keys(before[..., 4:].float()) + self.position[:before.size(1)]
        return self.layers(x + summary[:, None])

    def heads(self, h, target=None, rule="median", temperature=1.):
        def choose(logits, index):
            if target is not None:
                return target[..., index]
            if rule == "sample":
                return draw(logits.float()/temperature)
            return decode(logits, rule) if index < 2 else logits.argmax(-1)

        a, b = self.move(h).chunk(2, -1)
        lat, lon = choose(a, 2), choose(b, 3)
        h = h + .25*self.choice(4*lat+lon)
        btn = self.buttons(h)
        if target is not None:
            flags = target[..., 4:]
        elif rule == "sample":
            flags = (torch.rand_like(btn.float()) < (btn.float()/temperature).sigmoid()).long()
        else:
            flags = (btn > 0).long()
        h = h + self.flags(flags.float())
        lx = self.x(h)
        dx = choose(lx, 0)
        ly = self.y(h + .25*self.horizontal(dx))
        if target is not None:
            return lx, ly, a, b, btn
        return torch.cat((torch.stack((dx, choose(ly, 1), lat, lon), -1), flags), -1)

    def training_logits(self, h, actions, mask=None):
        before, target, valid = windows(actions)
        if mask is not None:
            before = torch.where(mask[..., None], neutral((1,), h.device), before)
        z = self.hidden(self.context(h.flatten(0, 1)), before.flatten(0, 1))
        logits = self.heads(z, target.flatten(0, 1))
        return logits, target, valid

    def loss(self, h, actions, mask=None, teacher_logits=None, live=None):
        logits, target, valid = self.training_logits(h, actions, mask)
        if live is not None:
            # Each simulation lane contains a single episode followed by padding.
            ticks = torch.arange(h.size(1), device=h.device)[:, None]*STRIDE
            ticks = ticks + torch.arange(HORIZON, device=h.device)
            valid = valid & (ticks < live.sum((1,2))[:, None, None])
        losses = []
        for i, l in enumerate(logits[:4]):
            a = target[..., i]
            mask = valid & (a < l.shape[-1])
            nll = F.cross_entropy(l.float().flatten(0, 1), a.masked_fill(~mask, -1).flatten(),
                                  ignore_index=-1, reduction="sum")
            if teacher_logits is not None:
                probs = teacher_logits[i].detach().float().softmax(-1)
                soft = -(probs*l.float().log_softmax(-1)).sum(-1)
                nll = .5*(nll + (soft*mask.flatten(0, 1)).sum())
            losses.append(nll / mask.sum().clamp_min(1))
        flags = target[..., 4:].flatten(0, 1).float()
        if teacher_logits is not None:
            flags = .5*(flags + teacher_logits[4].detach().float().sigmoid())
        buttons = F.binary_cross_entropy_with_logits(logits[4].float(), flags,
                                                     reduction="none").mean(-1)
        losses.append((buttons*valid.flatten(0, 1)).sum()/valid.sum())
        return torch.stack(losses)

    def generate(self, h, last, prefix, rule="median", length=HORIZON, temperature=1.):
        """Condition on tick t and the committed queue. Never replace committed controls."""
        if not 0 <= prefix.shape[1] < length <= HORIZON or not temperature > 0:
            raise ValueError("invalid commitment, plan length or temperature")
        context = self.context(h)
        seq = torch.cat((last[:, None], prefix), 1)
        for _ in range(prefix.size(1), length):
            z = self.hidden(context, seq)[:, -1]
            seq = torch.cat((seq, self.heads(z, rule=rule, temperature=temperature)[:, None]), 1)
        return seq[:, 1:]


class PlanPolicy(Policy):
    def __init__(self, c):
        if c.history or c.mouse_head != "flat":
            raise ValueError("planner has its own action embeddings and heads")
        super().__init__(c)
        del self.slots, self.head, self.dx, self.dy
        self.planner = Planner(c.width)

    def forward(self, patches, audio, present, targets, *, motion=None, mask=None, teacher_logits=None):
        h = self.observe(patches, audio, present, motion=motion)
        return self.planner.loss(h, pack(targets), mask, teacher_logits)


class Queue:
    """Keep the last executed tick and a non-revisable prefix per independent environment."""
    def __init__(self, batch, commit, device, stride=STRIDE):
        if stride not in (2, 4) or not 0 <= commit <= HORIZON-stride:
            raise ValueError("the plan needs room to refill the queue")
        self.stride = stride
        self.last = neutral((batch,), device)
        self.prefix = neutral((batch, commit), device)
        self.idle = neutral((1,), device)

    def inputs(self, fresh):
        return (torch.where(fresh[:, None], self.idle, self.last),
                torch.where(fresh[:, None, None], self.idle, self.prefix))

    def advance(self, plan):
        self.last.copy_(plan[:, self.stride-1])
        self.prefix.copy_(plan[:, self.stride:self.stride+self.prefix.shape[1]])
        return plan[:, :self.stride]
