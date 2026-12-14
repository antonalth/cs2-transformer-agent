"""Measure label quality, temporal predictability and self-fed planning on fixed demo states."""
import argparse
from pathlib import Path

import torch

from .benchmark import report
from .loop import controls
from .plan import pack, windows, neutral
from .plan_score import metrics, rollout
from .policy import degrees, labels
from .score import inputs
from .teacher import load_teacher


def audit(states, raw, target, source):
    angles = states[..., :90].unflatten(-1, (10, 9))[..., 3:5]
    pov = angles.gather(2, states[..., -1:].long().unsqueeze(-1).expand(-1,-1,1,2)).squeeze(2)
    turn = (pov[:, :-1]-pov[:, 1:]+180)%360-180
    total = raw[:, :-1].sum(2)
    error = (total-turn+180)%360-180
    quantized = degrees(target[..., :2])
    ref = raw[:, 4:].flatten(1, 2)
    def drift(x):
        return x.unfold(1, 16, 4).sum(-1).abs().mean().item()
    def fraction(x):
        return x.float().mean().item()
    def copy_sign(lag):
        x, y = ref[:, :-lag], ref[:, lag:]
        return fraction((x.sign()==y.sign())[y.abs()>=.5])
    report(stage="labels", source=source, clips=len(raw), zero=fraction(raw == 0),
           copy_sign=[copy_sign(k) for k in (1,4,8,16)],
           zero_bin=fraction(target[..., :2]==16), clipped=fraction(raw.abs()>30),
           active=fraction(ref.abs()>=.5), frame_match=fraction(error.abs()<.01),
           reversed_match=fraction((total+turn).abs()<.01), delta_mae=error.abs().mean().item(),
           zero_drift=drift(ref), quantized_drift=drift(quantized[:,4:].flatten(1,2)-ref),
           active_button=fraction(target[...,9]>0))


def score_prediction(pred, raw, target, **tags):
    # Positive predictions and sustained turns are rare. Report both active and quiet behavior.
    p, y = pred[:,4:,:,:2], raw[:,4:]
    still = y.abs()<.05
    moving = y.abs()>=.5
    sign = p.sign()==y.sign()
    active = p.abs()>=.5
    flags = pred[:,4:,:,9] > 0
    gt = target[:,4:,:,9] > 0
    quiet_before = raw[:,3:-1].abs().amax(2, keepdim=True)<.1
    onset = moving & quiet_before
    continued = moving & ~quiet_before
    report(stage="actions", **tags, **metrics(pred, raw, target),
           false_turn=active[still].float().mean().item(),
           recall=active[moving].float().mean().item(),
           after_quiet=onset.sum().item(), moving=moving.sum().item(),
           onset_sign=sign[onset].float().mean().item() if onset.any() else None,
           continued_sign=sign[continued].float().mean().item() if continued.any() else None,
           missed=(p[moving]==0).float().mean().item(),
           wrong=((~sign[moving]) & (p[moving]!=0)).float().mean().item(),
           active_button=flags.float().mean().item(),
           button_f1=(2*(flags & gt).sum()/(flags.sum()+gt.sum()).clamp_min(1)).item())


def likelihood(net, h, target, **tags):
    before, _, _ = windows(target)
    for idle in (False, True):
        mask = torch.ones((*h.shape[:2], 1), dtype=torch.bool, device=h.device) if idle else None
        loss = net.planner.loss(h, target, mask)
        report(stage="loss", idle=idle, **tags, mouse=loss[:2].sum().item(), total=loss.sum().item(),
               movement=loss[2:4].sum().item())
    # Tick at offset zero always has the immediately preceding recorded action.
    # Predict within-tick components without seeing any part of the current target.
    z = net.planner.hidden(net.planner.context(h.flatten(0,1)), before.flatten(0,1))
    acts = net.planner.heads(z, rule="median").unflatten(0,h.shape[:2])
    return controls(acts[:, :, :4], True)


def prefix_test(net, h, target, raw, tags):
    """Restart at every observation with one true preceding tick or idle and predict four ticks."""
    before, _, _ = windows(target)
    last = before[:,:,0].flatten(0,1)
    for rule in ("restart", "idle", "shuffled", "no_mouse"):
        x = last.clone()
        if rule == "idle":
            x = neutral((len(x),), x.device)
        if rule == "no_mouse":
            x[:, :2] = 16
        features = h.roll(1,0) if rule=="shuffled" else h
        acts = net.planner.generate(features.flatten(0,1), x, x[:,None][:,:0], length=4)
        pred = controls(acts.unflatten(0,h.shape[:2]), True)
        score_prediction(pred, raw, target, rule=rule, commit=0, **tags)


@torch.inference_mode()
def run(args):
    for source, states, mouse, keys, _ in inputs(args.snapshot, args.video, args.clips, args.native):
        if source == "local_video":
            break
        states, raw = states.cuda(), mouse.cuda()
        target = pack(labels(raw, keys.cuda()))
        audit(states, raw, target, source)
        for path in args.paths:
            model = load_teacher(path)
            tags = dict(source=source, model=path.stem)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.observe(states)
                if hasattr(model, "chunk"):
                    score_prediction(model.chunk.predict(h), raw, target, rule="chunk", commit=0, **tags)
                    continue
                pred = likelihood(model, h, target, **tags)
                score_prediction(pred, raw, target, rule="human_prior", commit=0, **tags)
                if args.prefix_test:
                    prefix_test(model, h, target, raw, tags)
                for rule in args.rules:
                    for commit in args.commit:
                        torch.manual_seed(6210)
                        pred = rollout(model, h, commit, rule)
                        score_prediction(pred, raw, target, rule=rule, commit=commit, **tags)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "video", "native"):
        p.add_argument(key, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--clips", type=int, default=128)
    p.add_argument("--prefix-test", action="store_true")
    p.add_argument("--rules", nargs="+", default=["median", "cool", "sample"])
    p.add_argument("--commit", type=int, nargs="+", default=[0, 8])
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
