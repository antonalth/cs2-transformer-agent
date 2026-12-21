"""Short causal control priors for the offline visual DM actor."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Steering:
    smooth: float = 0.
    drive: float = 0.
    persist: float = 0.
    lateral: float = 0.
    gentle: float = 0.
    recover: float = 0.
    feedback: float = 0.
    retention: float = 0.
    settle: float = 0.
    damping: float = 0.
    glide: float = 0.
    continuity: float = 0.

    def __post_init__(self):
        if not (0 <= self.smooth <= 100 and -5 <= self.drive <= 5 and 0 <= self.persist <= 5
                and -3 <= self.lateral <= 4 and 0 <= self.gentle <= 5 and 0 <= self.recover <= 5
                and -20 <= self.feedback <= 20 and 0 <= self.retention < 1 and 0 <= self.settle < 1
                and 0 <= self.damping <= 2 and 0 <= self.glide <= 2 and 0 <= self.continuity <= 8):
            raise ValueError('invalid steering parameters')


def settle(plan, past, retention):
    """Low-pass small camera corrections. Let faster plans start and stop promptly."""
    speed2 = torch.maximum(plan.square().sum(-1, keepdim=True).amax(1, keepdim=True),
                           past.square().sum(-1, keepdim=True))
    decay = retention/(1.+speed2)
    steps = []
    for v in plan.split(1, dim=1):
        past = torch.lerp(v, past, decay)
        steps.append(past)
    return torch.cat(steps, dim=1)


def smoothing_matrix(weight):
    """Least squares over four ticks. The only history is the last issued velocity.

    Penalize changes in angular velocity and deviation from the predicted path,
    with extra weight on preserving net displacement. No future image is used.
    """
    eye = torch.eye(4, dtype=torch.float64)
    diff = eye - torch.diag(torch.ones(3, dtype=eye.dtype), -1)
    target = eye + 1.5*torch.ones_like(eye)
    matrix = torch.linalg.solve(target + weight*(diff.T@diff),
                                torch.cat((target, weight*diff.T[:, :1]), dim=1))
    return matrix.float()


class SteeredDecoder:
    def __init__(self, cfg, decoder, rgb, threshold):
        self.cfg, self.decoder, self.threshold = cfg, decoder, threshold
        self.matrix = smoothing_matrix(cfg.smooth).to(rgb.device)
        self.velocity = torch.zeros(len(rgb), 1, 2, device=rgb.device)
        self.keys = torch.zeros(len(rgb), 2, dtype=torch.long, device=rgb.device)
        self.axis = torch.arange(3, device=rgb.device)
        if cfg.continuity:
            self.prev_button = torch.zeros(len(rgb), device=rgb.device)
        if cfg.feedback:
            self.recent = torch.zeros(len(rgb), device=rgb.device)
        if cfg.recover:
            self.rgb = rgb
            self.anchor = torch.zeros_like(rgb[:, 48:176:8, 24:296:8])
            self.age = torch.zeros(len(rgb), dtype=torch.long, device=rgb.device)
            self.timer = torch.zeros_like(self.age)
            self.sign = torch.ones_like(self.age)

    def recovery(self, fresh, navigating):
        # Compare downsampled central views with a fixed anchor. Cancel the
        # short detour immediately on contact or a new life.
        now = self.rgb[:, 48:176:8, 24:296:8]
        changed = (now.float()-self.anchor.float()).abs().mean((1,2,3)) > 12.
        stop = fresh | ~navigating
        reset = stop | changed | (self.timer > 0)
        self.anchor.copy_(torch.where(reset[:, None, None, None], now, self.anchor))
        self.age = torch.where(reset, 0, self.age+1)
        start = self.age >= 15
        self.timer = torch.where(stop, 0, torch.where(start, 9, (self.timer-1).clamp_min(0)))
        self.sign = torch.where(fresh, 1, torch.where(start, -self.sign, self.sign))
        return torch.sin(self.timer*(torch.pi/10.))*self.sign

    def __call__(self, controls, generator, fresh, confidence):
        cfg = self.cfg
        if cfg.drive or cfg.persist or cfg.lateral or cfg.recover:
            xy, a, b, flags = controls
            # Bias navigation only when the image readout defers to the recurrent policy.
            navigating = (confidence <= self.threshold)[:, None, None]
            last = self.keys.masked_fill(fresh[:, None], 0)
            prior = (last[:, :, None] == self.axis) & (self.axis != 0)
            side, forward = (cfg.persist*prior).unbind(1)
            side = side + cfg.lateral*(self.axis != 0)
            forward = forward + cfg.drive*(self.axis == 1)
            if cfg.recover:
                detour = self.recovery(fresh, navigating[:, 0, 0])
                direction = torch.where(detour > 0, 2, 1)
                side = side + 5.*detour.abs()[:, None]*(self.axis == direction[:, None])
                xy = xy.clone()
                xy[:, :, 0] += cfg.recover*detour[:, None]
            controls = (xy, a+navigating*side[:, None], b+navigating*forward[:, None], flags)
        if cfg.feedback:
            # Negative feedback on repeated decisions, using the policy's own
            # emitted bits. Each new life begins with an empty input history.
            self.recent.masked_fill_(fresh, 0.)
            flags = controls[3].clone()
            flags[..., 5] -= cfg.feedback*self.recent[:, None]
            controls = (*controls[:3], flags)
        if cfg.continuity:
            # Bias the next button draw toward keeping its previous state.
            # Record the bias before sampling so the PPO replay still agrees.
            flags = controls[3].clone()
            last_button = self.prev_button.masked_fill(fresh, 0.)
            flags[..., 5] += cfg.continuity*(last_button[:, None]-.4)
            controls = (*controls[:3], flags)
        u = self.decoder(controls, generator)
        if cfg.continuity:
            self.prev_button.copy_(u[:, 0, 9])
        if cfg.feedback:
            self.recent.lerp_(u[..., 9].mean(1), 1.-cfg.retention)
        if cfg.persist:
            self.keys.copy_(u[:, -1, 2:4])
        if cfg.damping or cfg.glide:
            # Suppress low-amplitude oscillations without carrying velocity
            # across decisions. The operation has no view of future frames.
            speed = u[..., :2].square().sum(-1, keepdim=True).mean(1, keepdim=True)
            strength = cfg.damping**2
            if cfg.glide:
                # Optional alternative for the visual navigation branch.
                strength = torch.where(confidence <= self.threshold, cfg.glide**2, strength)[:, None, None]
            u[..., :2] *= speed/(speed+strength).clamp_min(1e-12)
        if cfg.smooth or cfg.settle:
            past = self.velocity.masked_fill(fresh[:, None, None], 0.)
            v = self.matrix @ torch.cat((u[..., :2], past), dim=1)
            if cfg.gentle:
                # Preserve small, already smooth adjustments. Ease sudden changes.
                jump = (u[:, :1, :2]-past).norm(dim=-1, keepdim=True)
                v = torch.lerp(u[..., :2], v, (jump/cfg.gentle).clamp_max(1.))
            if cfg.settle:
                v = settle(v, past, cfg.settle)
            u[..., :2] = v.clamp(-30., 30.)
            self.velocity.copy_(u[:, -1:, :2])
        return u
