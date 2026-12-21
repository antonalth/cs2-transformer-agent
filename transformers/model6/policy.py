"""Model6 causal policy. Inputs are visual patches, past stereo audio and its availability."""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .data import BUTTONS
from .mouse import HEADS, decode, gated
from .motion import DIM as MOTION_DIM, GRID_DIM


@dataclass(frozen=True)
class Config:
    width: int = 768
    layers: int = 12
    heads: int = 12
    kv: int = 4
    ff: int = 2048
    context: int = 64
    patches: int = 300
    feature_dim: int = 384
    history: bool = False
    mouse_head: str = "flat"
    motion: bool = False
    regions: bool = False
    grid: bool = False

    @property
    def motion_dim(self):
        return GRID_DIM if self.grid else MOTION_DIM

    @property
    def dim(self):
        return self.width // self.heads


def packed_attention(q, k, v, mask):
    """Keep the original KV cache size for masked single-frame GQA decoding."""
    b, heads, length, d = q.shape
    kv = k.size(1)
    group = heads//kv
    # Reshape adjacent query heads into rows, repeating only the tiny query mask.
    rows = q.reshape(b, kv, group*length, d)
    scores = F.scaled_dot_product_attention(rows, k, v, attn_mask=mask.repeat(1, 1, group, 1))
    return scores.reshape_as(q)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.packed_decode = False
        self.norm = nn.RMSNorm(c.width, eps=1e-6)
        self.qkv = nn.Linear(c.width, (c.heads+2*c.kv)*c.dim, bias=False)
        self.qnorm = nn.RMSNorm(c.dim, eps=1e-6)
        self.knorm = nn.RMSNorm(c.dim, eps=1e-6)
        self.proj = nn.Linear(c.width, c.width, bias=False)
        self.up = nn.Sequential(nn.RMSNorm(c.width, eps=1e-6), nn.Linear(c.width, 2*c.ff, bias=False))
        self.down = nn.Linear(c.ff, c.width, bias=False)

    def attend(self, x, cos, sin, mask, cache=None, write=None):
        def rotate(y):
            a, b = y.chunk(2, dim=-1)
            return torch.cat((a*cos - b*sin, b*cos + a*sin), -1).to(v.dtype)

        c = self.c
        qkv = self.qkv(self.norm(x)).unflatten(-1, (-1, c.dim)).transpose(1, 2)
        q, k, v = qkv.split((c.heads, c.kv, c.kv), 1)
        q, k = rotate(self.qnorm(q)), rotate(self.knorm(k))
        if cache is not None and write is None:
            # Recurrent PPO. History at the segment boundary is a fixed input.
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        elif cache is not None:
            idx = write[:, None, :, None].expand_as(k)
            k = cache[0].scatter_(2, idx, k)
            v = cache[1].scatter_(2, idx, v)
        if hasattr(self,'silent_key'):
            # Optional query-dependent null read. Never append it to the KV history.
            assert isinstance(mask,torch.Tensor) and mask.dtype==torch.bool
            null = self.silent_key.to(k.dtype).expand(len(k),-1,-1,-1)
            k = torch.cat((k,null),dim=2)
            v = torch.cat((v,torch.zeros_like(null)),dim=2)
            mask = F.pad(mask,(0,1),value=True)
        if isinstance(mask,tuple):
            out = torch.cat([F.scaled_dot_product_attention(a,b,c,attn_mask=m)
                             for a,b,c,m in zip(q.chunk(2,1),k.chunk(2,1),v.chunk(2,1),mask,strict=True)],1)
        elif mask is not None and mask.ndim == 1:
            # Packed training. Offsets delimit independent POVs in a flat row.
            from torch.nn.attention.varlen import varlen_attn
            packed = [z.transpose(1, 2).flatten(0, 1) for z in (q, k, v)]
            out = varlen_attn(*packed, mask, mask, x.size(1), x.size(1),
                              window_size=(-1, 0)).view_as(q.transpose(1, 2)).transpose(1, 2)
        elif cache is not None and self.packed_decode:
            out = packed_attention(q, k, v, mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                  is_causal=mask is None, enable_gqa=True)
        return out.transpose(1, 2).flatten(2)

    def forward(self, x, cos, sin, mask, cache=None, write=None):
        return self.finish(x, self.attend(x, cos, sin, mask, cache, write))

    def finish(self, x, attended):
        x = x + self.proj(attended)
        a, b = self.up(x).chunk(2, -1)
        return x + self.down(F.silu(a)*b)


def bins(delta):
    x = delta.float().clamp(-30, 30)
    return (16 + 16*x.sign()*torch.log1p(x.abs()*8.5)/math.log(256)).round().long()


def degrees(index):
    x = (index.float()-16)/16
    return x.sign()*torch.expm1(x.abs()*math.log(256))/8.5


HISTORY_DIM = 2 * (33 + 33 + 4 + 4 + len(BUTTONS))


def action_features(actions):
    """Encode two executed slots. A fourth direction code represents ambiguous demo input."""
    parts = []
    for a, n in zip(actions[:4], (33, 33, 4, 4), strict=True):
        x = torch.zeros((*a.shape, n), dtype=torch.float32, device=a.device)
        parts.append(x.scatter_(-1, a.unsqueeze(-1), 1.))
    return torch.cat((*parts, actions[4].float()), -1).flatten(-2)


def previous_actions(actions, dropout=0.):
    """Each training frame can see at most the two slots from the previous observation."""
    h = action_features(actions)
    h = torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), 1)
    if dropout:
        h = h.masked_fill(torch.rand_like(h[..., :1]) < dropout, 0)
    return h


class RegionalRead(nn.Module):
    """Each frame's temporal decision can look back at 12 independent 5x5 tiles."""
    def __init__(self, c):
        super().__init__()
        if c.patches != 300:
            raise ValueError("regional read expects 15x20 patches")
        self.q = nn.Linear(c.width, 12*128)
        self.kv = nn.Linear(c.feature_dim, 256)
        self.out = nn.Linear(12*128, c.width, bias=False)

    def read(self, h, patches):
        n = len(h)
        # 3 rows, 4 columns. Two attention heads within each tile.
        q = self.q(h).view(n, 12, 2, 1, 64)
        kv = self.kv(patches).view(n, 3, 5, 4, 5, 2, 2, 64)
        k, v = kv.transpose(2, 3).reshape(n, 12, 25, 2, 2, 64).unbind(3)
        weights = (q * k.transpose(2, 3)).sum(-1).mul(.125).softmax(-1)
        return (weights[..., None] * v.transpose(2, 3)).sum(-2).flatten(2)

    def forward(self, h, patches):
        return self.out(self.read(h.flatten(0, 1), patches).flatten(1)).reshape_as(h)


def stereo_encoder(width):
    return nn.Sequential(nn.Conv1d(2, 64, 32, 16), nn.SiLU(),
                         nn.Conv1d(64, 96, 7, 4), nn.SiLU(),
                         nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(384, width))


class Policy(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        if c.width % c.heads or c.heads % c.kv or c.dim % 2 or c.context < 1:
            raise ValueError("invalid attention geometry")
        self.c = c
        self.position = nn.Parameter(torch.randn(1, c.patches, c.feature_dim)*.02)
        self.queries = nn.Parameter(torch.randn(1, 3, c.width)*.02)
        self.vis_norm = nn.LayerNorm(c.feature_dim)
        self.pool = nn.MultiheadAttention(c.width, c.heads, kdim=c.feature_dim,
                                          vdim=c.feature_dim, batch_first=True)
        self.audio = stereo_encoder(c.width)
        self.decision = nn.Embedding(2, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.final = nn.RMSNorm(c.width, eps=1e-6)
        self.mouse_width = HEADS[c.mouse_head]
        if c.mouse_head != "joint":
            self.slots = nn.Parameter(torch.randn(2, c.width)*.02)
        self.head = nn.Sequential(nn.Linear(c.width, c.width), nn.SiLU(),
                                  nn.Linear(c.width, 2*(self.mouse_width+6+len(BUTTONS))))
        if c.mouse_head != "joint":
            self.dx = nn.Embedding(33, 64)
            self.dy = nn.Sequential(nn.Linear(c.width+64, c.width), nn.SiLU(), nn.Linear(c.width, self.mouse_width))
        self.register_buffer("freq", 10000 ** (-torch.arange(0, c.dim, 2).float()/c.dim))
        if c.history:
            self.history_proj = nn.Linear(HISTORY_DIM, c.width, bias=False)
        if c.grid and not c.motion:
            raise ValueError("the motion grid requires motion inputs")
        if c.motion:
            hidden = 384 if c.grid else 128
            self.motion_proj = nn.Sequential(nn.Linear(c.motion_dim, hidden, bias=False), nn.SiLU(),
                                             nn.Linear(hidden, c.width, bias=False))
        if c.regions:
            self.regions = RegionalRead(c)

    def new_cache(self, batch, dtype=None):
        dev = self.queries.device
        c = self.c
        shape = (c.layers, 2, batch, c.kv, 4*c.context, c.dim)
        return (torch.zeros(shape, device=dev, dtype=dtype or self.queries.dtype),
                torch.zeros(batch, device=dev, dtype=torch.long))

    def forward(self, patches, audio, present, dx=None, *, cache=None, reset=None, sample=False,
                history=None, decoder="mode", motion=None):
        """[B,T,P,D], [B,T,2,1500], [B,T]. dx is optional, only conditions dy."""
        h = self.observe(patches, audio, present, cache=cache, reset=reset, history=history, motion=motion)
        return self.actions(h, dx, sample=sample, decoder=decoder)

    def observe(self, patches, audio, present, *, cache=None, reset=None, history=None, motion=None,
                return_tiles=False, packed=None, prefix=None):
        b, t = patches.shape[:2]
        dev = patches.device
        f = self.vis_norm(patches.flatten(0, 1)) + self.position
        vis = self.pool(self.queries.expand(b*t, -1, -1), f, f, need_weights=False)[0]
        if audio is None and present is None:
            decision = self.decision.weight[0].expand(b*t, -1)
        else:
            avail = present.reshape(-1, 1)
            sound = self.audio(audio.flatten(0, 1)).masked_fill(~avail, 0)
            decision = sound + self.decision(avail[:, 0].long())
        if self.c.history:
            if history is None or history.shape != (b, t, HISTORY_DIM):
                raise ValueError("history model requires previous executed slots or an explicit zero buffer")
            if cache is not None:
                fresh = cache[1] == 0
                if reset is not None:
                    fresh = fresh | reset
                history = history.masked_fill(fresh[:, None, None], 0)
            decision = decision + self.history_proj(history.flatten(0, 1))
        elif history is not None:
            raise ValueError("history supplied to a policy without history inputs")
        x = torch.cat((vis, decision[:, None]), 1).view(b, t*4, -1)

        mask = write = None
        if prefix is not None and (packed is None or cache is not None or packed[0].ndim != 4):
            raise ValueError('recurrent replay requires an explicit causal mask and positions')
        if packed is not None:
            if cache is not None or reset is not None:
                raise ValueError('invalid packed training context')
            mask, pos = packed
            if t > self.c.context:
                # Only allow longer clips with a dense mask. Intersect the
                # caller's life boundaries with the same window as live KV.
                if prefix is not None or mask.ndim != 4 or mask.dtype != torch.bool:
                    raise ValueError('invalid packed training context')
                frame = torch.arange(t, device=dev).repeat_interleave(4)
                mask = mask & (frame[:, None]-frame[None] < self.c.context).tril()
        elif cache is None:
            if reset is not None:
                raise ValueError("split training sequences at resets")
            pos = torch.arange(t, device=dev)[None]
            if t > self.c.context:
                # Slower reference for verifying the cyclic cache across wraps.
                frame = pos[0].repeat_interleave(4)
                mask = (frame[:, None]-frame[None] < self.c.context).tril()
        else:
            if t != 1 or torch.is_grad_enabled():
                raise ValueError("cache requires single-frame inference with gradients off")
            kv, counter = cache
            if reset is not None:
                counter.masked_fill_(reset, 0)
            pos = counter[:, None]
            write = (pos % self.c.context)*4 + torch.arange(4, device=dev)
            columns = torch.arange(4*self.c.context, device=dev)[None, None, :]
            older = (columns//4 < pos[:, :, None].clamp(max=self.c.context))
            current = columns//4 == write[:, :1, None]//4
            mask = torch.where(current, columns <= write[:, :, None], older)[:, None]

        phase = pos.repeat_interleave(4, dim=1)[:, None, :, None] * self.freq
        cos, sin = phase.cos(), phase.sin()
        for i, block in enumerate(self.blocks):
            memory = prefix[i] if prefix is not None else (None if cache is None else kv[i])
            x = block(x, cos, sin, mask, memory, write)
        if cache is not None:
            counter.add_(1)
        h = self.final(x[:, 3::4])
        tiles = None
        if self.c.regions:
            tiles = self.regions.read(h.flatten(0, 1), f).view(b, t, 12, 128)
            h = h + self.regions.out(tiles.flatten(2))
        if self.c.motion:
            if motion is None or motion.shape != (b, t, self.c.motion_dim):
                raise ValueError("motion features required for each observation")
            h = h + self.motion_proj(motion)
        elif motion is not None:
            raise ValueError("unexpected motion input")
        return (h, tiles) if return_tiles else h

    def actions(self, h, dx=None, *, sample=False, decoder="mode"):
        """Marginal X followed by Y conditional on the chosen, sampled or supplied X."""
        raw, lat, lon, btn = self.head(h).unflatten(-1, (2, -1)).split((self.mouse_width, 3, 3, len(BUTTONS)), -1)
        if self.c.mouse_head == "joint":
            joint = raw.float().unflatten(-1, (33, 33))
            lx = joint.logsumexp(-1)
        else:
            lx = gated(raw) if self.c.mouse_head == "gated" else raw
        if dx is None:
            dx = draw(lx) if sample else decode(lx, decoder)
        elif sample:
            raise ValueError("cannot supply teacher labels when sampling")
        if self.c.mouse_head == "joint":
            ly = joint.gather(-2, dx[..., None, None].expand(*dx.shape, 1, 33)).squeeze(-2)
        else:
            ly = self.dy(torch.cat((h.unsqueeze(-2)+self.slots, self.dx(dx)), -1))
            if self.c.mouse_head == "gated":
                ly = gated(ly)
        logits = (lx, ly, lat, lon, btn)
        if not sample:
            return logits
        actions = (dx, draw(ly), draw(lat), draw(lon), torch.rand_like(btn.float()) < btn.float().sigmoid())
        return actions, log_prob(logits, actions)


def draw(logits):
    # Gumbel-max across all slots without per-item host synchronization.
    return (logits.float() - torch.empty_like(logits, dtype=torch.float32).exponential_().log()).argmax(-1)


def greedy(logits, decoder="mode"):
    """Use only logits from an unconditioned forward pass for self-fed evaluation."""
    return (*(decode(x, decoder) for x in logits[:2]), *(x.argmax(-1) for x in logits[2:4]),
            logits[-1] > 0)


def log_prob(logits, actions):
    """Per executed slot. Caller masks cancelled slots before reducing."""
    lp = sum(x.float().log_softmax(-1).gather(-1, a[..., None]).squeeze(-1)
             for x, a in zip(logits[:4], actions[:4], strict=True))
    return lp - F.binary_cross_entropy_with_logits(logits[-1].float(), actions[-1].float(),
                                                    reduction="none").sum(-1)


def labels(mouse, keys):
    """Opposing directions are ambiguous and excluded from that group's loss."""
    a, b, c, d = keys[..., :4].unbind(-1)
    return (bins(mouse[..., 0]), bins(mouse[..., 1]), a.long()+2*b.long(),
            c.long()+2*d.long(), keys[..., 4:])


def bc_loss(logits, actions, mouse_zero_weight=1.):
    losses = []
    for i, (x, a) in enumerate(zip(logits[:4], actions[:4], strict=True)):
        if i < 2 and mouse_zero_weight != 1.:
            weights = torch.where(a == 16, mouse_zero_weight, 1.).flatten()
            nll = F.cross_entropy(x.float().flatten(0, -2), a.flatten(), reduction="none")
            losses.append((nll * weights).sum() / weights.sum())
            continue
        valid = a < x.shape[-1]
        loss = F.cross_entropy(x.float().flatten(0, -2), a.masked_fill(~valid, -1).flatten(),
                               ignore_index=-1, reduction="sum")
        losses.append(loss / valid.sum().clamp_min(1))
    losses.append(F.binary_cross_entropy_with_logits(logits[-1].float(), actions[-1].float()))
    return torch.stack(losses)
