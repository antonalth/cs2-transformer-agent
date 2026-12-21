"""Visual, recurrent residual policy for the offline solo simulator."""
import torch
from torch import nn


class TemporalHead(nn.Module):
    """Keep the original action chunk as the zero point of the new policy."""
    actions = 8
    context = 27

    def __init__(self, width=512, memory=96):
        super().__init__()
        self.width, self.memory = width, memory
        self.scope = None
        self.visual = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.Tanh())
        self.inputs = nn.Sequential(nn.Linear(self.context, 48), nn.Tanh())
        self.gru = nn.GRU(96, memory)
        self.actor = nn.Linear(memory, self.actions)
        self.value = nn.Linear(memory, 2)
        for out in (self.actor, self.value):
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)

    def forward(self, image, inputs, state=None):
        x = torch.cat((self.visual(image.float()), self.inputs(inputs)), -1)
        h, state = self.gru(x, state)
        return 2.5*torch.tanh(self.actor(h)/2.5), self.value(h), state

    def export(self):
        return dict(width=self.width, memory=self.memory,
                    scope_temp=self.scope.temperature if self.scope is not None else None,
                    weights={k:v.detach().cpu() for k,v in self.state_dict().items()})

    @classmethod
    def load(cls, data):
        net = cls(data['width'], data['memory'])
        if data.get('scope_temp') is not None:
            from .dm_transfer import ScopeHead
            net.scope = ScopeHead(data['scope_temp'])
        net.load_state_dict(data['weights'])
        return net


def inputs(point, score, controls, previous, fresh, active):
    """Information available before choosing the current action. No simulator state."""
    xy, side, walk, flags = controls
    prior = previous.masked_fill(fresh[:, None, None], 0.)
    # Centered local image features are only meaningful with a confident readout.
    px, py, depth = point.unbind(-1)
    loc = torch.stack(((px-160)/16, (py-120)/16, depth), -1).clamp(-3, 3)*active[:, None]
    status = torch.stack((score.clamp(-4., 4.)/2, active, fresh), -1)
    intent = torch.cat((xy.mean(1)/4, side[:, 0].softmax(-1), walk[:, 0].softmax(-1),
                        torch.stack((flags[..., 1], flags[..., 5]), -1).sigmoid().mean(1)), -1)
    past = torch.cat((prior[:, :, :2].sum(1)/16, prior[:, :, 2:].mean(1)), -1)
    return torch.cat((loc, status, intent, past), -1).clamp(-4, 4)


def adjust(controls, latent, active, gain, travel_camera=1.):
    """One bounded, short-lived plan modulates the original four-tick decoder."""
    lateral, move, advance, retreat, first, second, yaw, pitch = (latent*gain).tanh().unbind(-1)
    xy, side, walk, flags = controls
    dx = yaw*torch.where(active, .075, .38*travel_camera)
    dy = pitch*torch.where(active, .06, .045*travel_camera)
    xy = xy + torch.stack((dx, dy), -1)[:, None]
    side = side + torch.stack((-1.4*move, -lateral, lateral), -1)[:, None]
    walk = walk + torch.stack((advance*0, 1.2*advance, retreat), -1)[:, None]
    flags = flags.clone()
    flags[..., 5] += (1.45*first*active)[:, None]
    flags[..., 1] += (1.25*second*active)[:, None]
    return xy, side, walk, flags


class TemporalDecoder:
    """Refresh a plan every four observations, or when the visual branch or life changes.

    The GRU observes every decision. Its state spans the match, but pending controls
    and key feedback are cleared on respawn. The original filter still shapes the
    executed camera velocities. Training samples plans on a separate random stream.
    """
    def __init__(self, actor, decoder, head, gain=1., memory='match', probe=False, travel_camera=1.):
        if memory not in ('match', 'life', 'frame'):
            raise ValueError('unknown temporal memory mode')
        self.memory = memory
        self.probe = probe
        self.travel_camera = travel_camera
        self.actor, self.decoder, self.head, self.gain = actor, decoder, head, gain
        self.reset_match()

    def reset_match(self, sampler=None, noise=1.):
        self.state = None
        self.sampler = sampler
        self.noise = noise
        self.previous = self.actor.rgb.new_zeros((len(self.actor.rgb), 4, 11), dtype=torch.float32)
        self.plan = self.previous.new_zeros(len(self.previous), self.head.actions)
        self.age = self.previous.new_full((len(self.previous),), 4)
        self.wait = torch.zeros_like(self.age)
        self.last = self.age.bool()
        self.rows = []

    def __call__(self, controls, generator, fresh, confidence, *, route_context=None):
        active = confidence > self.actor.threshold
        x = inputs(self.actor.point, confidence, controls, self.previous, fresh, active)
        if route_context is not None:
            x = torch.cat((x, route_context), -1)
        h = self.actor.hidden
        # Evaluation ablations only. Keep the underlying visual policy and its
        # original controller history intact. Change just the new recurrent state.
        if self.memory == 'frame':
            self.state = None
        elif self.memory == 'life' and self.state is not None:
            self.state = self.state.masked_fill(fresh[None, :, None], 0.)
        mean, val, self.state = self.head(h[None], x[None], self.state)
        mean = mean[0]
        renew = fresh | (active != self.last) | (self.age >= 4)
        latent = mean
        if self.sampler is not None:
            latent = mean + self.noise*torch.randn(mean.shape, device=mean.device, generator=self.sampler)
            # h is reused by the CUDA graph. All other entries are fresh tensors.
            self.rows.append((h.clone(), x, mean, val[0], latent, renew))
        elif self.probe:
            self.rows.append((h.clone(), x, mean, renew))
        self.plan = torch.where(renew[:, None], latent, self.plan)
        self.age = torch.where(renew, 1., self.age+1.)
        self.last = active
        biased = adjust(controls, self.plan, active, self.gain, self.travel_camera)
        if self.head.scope is not None:
            self.wait.masked_fill_(fresh, 0)
            self.eligible = active & (self.wait <= 0)
            visual = self.head.scope(self.actor.extra[0])
            biased[3][..., 6] = self.head.scope.logits(visual, self.eligible)
        self.previous = self.decoder(biased, generator, fresh, confidence)
        if self.head.scope is not None:
            self.wait = torch.where(self.previous[..., 10].any(1), 12, self.wait-1)
        return self.previous

    def trajectory(self):
        result = tuple(torch.stack(col) for col in zip(*self.rows))
        self.rows.clear()
        return result

    @torch.no_grad()
    def probe_history(self):
        """Truncate only the residual GRU on identical recorded observations.

        For each world, use the most recent actual plan at six fixed times.
        No counterfactual action is applied to the live simulator.
        """
        h, x, online, renew = self.trajectory()
        if self.memory != 'match' or len(h) != 960:
            raise ValueError('history probes require a complete match with uninterrupted memory')
        full = self.head(h, x)[0]
        torch.testing.assert_close(full, online, atol=.003, rtol=.001)
        t = torch.arange(len(h), device=h.device)[:, None]
        ends = torch.where(renew, t, -1).cummax(0).values[319::128].flatten()
        lane = torch.arange(h.shape[1], device=h.device).repeat(len(ends)//h.shape[1])
        if ends.min().item() < 255:
            raise RuntimeError('missing recent plan')
        reference = (self.gain*online[ends, lane]).tanh()
        norm = reference.square().mean().sqrt()
        rows = {}
        for length in (1, 4, 16, 64, 256):
            ids = ends[None, :] - torch.arange(length-1, -1, -1, device=h.device)[:, None]
            replay = self.head(h[ids, lane], x[ids, lane])[0][-1]
            delta = (self.gain*replay).tanh()-reference
            rows[length] = float(delta.square().mean().sqrt())
        return dict(samples=len(ends), scale=float(norm), rms_difference=rows)
