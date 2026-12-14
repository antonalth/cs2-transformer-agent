"""Recorded and re-rendered validation with self-fed planned controls and fixed observations."""
import argparse
from pathlib import Path

import torch

from .benchmark import report
from .fast import capture
from .loop import load, controls
from .motion import Motion
from .plan import PlanPolicy, Queue, pack
from .policy import labels, greedy
from .render import Renderer
from .score import inputs
from .teacher import Teacher, load_teacher


def diagnose(model, name, mode, h, cue, target):
    """Permute whole clips, preserving temporal order and internal motion statistics."""
    variants = {"intact": h, "all_shuffled": h.roll(1, 0)}
    if cue is not None:
        visual = h-cue
        variants.update(patches_shuffled=visual.roll(1, 0)+cue, flow_shuffled=visual+cue.roll(1, 0))
    for perturb, features in variants.items():
        for masked in (False, True):
            mask = torch.ones((*h.shape[:2], 1), device=h.device, dtype=torch.bool) if masked else None
            losses = model.planner.loss(features, target, mask)
            report(stage="ablation", source=mode, model=name, inputs=perturb, idle=masked,
                   total=losses.sum().item(), mouse=losses[:2].sum().item(),
                   move=losses[2:4].sum().item(), buttons=losses[4].item())


def rollout(model, features, commit, rule):
    b = len(features)
    queue = Queue(b, commit, features.device)
    frame = features[:, 0].contiguous()
    fresh = torch.ones(b, dtype=torch.bool, device=features.device)

    def decode():
        last, prefix = queue.inputs(fresh)
        plan = model.planner.generate(frame, last, prefix, "sample" if rule == "cool" else rule,
                                      temperature=.8 if rule == "cool" else 1.)
        return controls(queue.advance(plan), True)

    for _ in range(3):
        decode()
    graph = capture(decode)
    out = []
    for current in features.unbind(1):
        frame.copy_(current)
        out.append(graph().clone())
        fresh.zero_()
    return torch.stack(out, 1)


def metrics(pred, raw, target):
    # Discard 250 ms of startup including any initially committed idle prefix.
    p, raw, target = (a[:,4:].flatten(1,2) for a in (pred, raw, target))
    delta = p[..., :2]-raw
    def drift(error):
        return error.unfold(1,16,4).sum(-1).abs().mean().item()
    good = (target[..., 2:4] < 3).all(-1)
    movement = (p[..., 2:4] == target[..., 2:4]).all(-1)
    moving = raw.abs() >= .5
    sign = p[..., :2].sign() == raw.sign()
    return dict(mae=delta.abs().mean().item(), zero=raw.abs().mean().item(),
                drift=drift(delta), drift_zero=drift(raw), movement=movement[good].float().mean().item(),
                turn_sign=sign[moving].float().mean().item(),
                turn_per_second=p[..., :2].abs().sum(-1).mean().item()*64,
                human_turn=raw.abs().sum(-1).mean().item()*64)


@torch.inference_mode()
def run(args):
    from transformers import AutoModel
    from .vision import FrozenSmall
    vision = FrozenSmall(AutoModel.from_pretrained(args.vision, local_files_only=True).cuda().eval())
    models = {path.name: load(path) for path in args.checkpoints}
    flow = Motion("cuda", grid=any(m.c.grid for m in models.values()))
    teachers = {}
    for path in args.teachers:
        teachers[path.name] = load_teacher(path)
    with Renderer(args.work/"build/libm6render.so", args.asset, "de_dust2", 64, backend="optix") as render:
        for mode, observations, mouse, keys, _ in inputs(args.snapshot, args.video, 32, args.native):
            mouse = mouse.cuda()
            target = pack(labels(mouse, keys.cuda()))
            features = {key: [] for key in models}
            cues_all = []
            for start in range(0, len(mouse), 16):
                patches, cues = [], []
                for row in observations[start:start+16]:
                    rgb = render(row.cuda()) if mode != "local_video" else torch.tensor(row,device="cuda")
                    patches.append(vision(rgb))
                    cues.append(flow.clip(rgb))
                x = torch.stack(patches)
                cues_all.append(torch.stack(cues))
                audio = x.new_zeros(*x.shape[:2], 2, 1500)
                present = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for name, model in models.items():
                        motion = cues_all[-1][..., -model.c.motion_dim:] if model.c.motion else None
                        h = model.observe(x, audio, present, motion=motion)
                        features[name].append(h)
            # The same local states and labels back both local sources. Score them only once.
            active = models if mode == "local_video" else {**models, **teachers}
            for name, model in active.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    structured = isinstance(model, Teacher)
                    planner = structured or isinstance(model, PlanPolicy)
                    h = model.observe(observations.cuda()) if structured else torch.cat(features[name])
                    if structured and hasattr(model, "chunk"):
                        report(stage="validation", source=mode, model=name, commit=0, rule="chunk",
                               **metrics(model.chunk.predict(h), mouse, target))
                        continue
                    if args.diagnose and planner:
                        cue = None
                        if not structured and model.c.motion:
                            cue = model.motion_proj(torch.cat(cues_all)[..., -model.c.motion_dim:])
                        diagnose(model, name, mode, h, cue, target)
                    for rule in (("median", "sample", "cool") if planner else ("median", "sample")):
                        for commit in ((0, 8) if planner else (0,)):
                            torch.manual_seed(6210)
                            if planner:
                                pred = rollout(model, h, commit, rule)
                            else:
                                actions = (model.actions(h, sample=True)[0] if rule == "sample" else
                                           greedy(model.actions(h, decoder=rule), rule))
                                pred = controls(pack(actions).flatten(0,1), False).unflatten(0, h.shape[:2])
                            report(stage="validation", source=mode, model=name, commit=commit, rule=rule,
                                   **metrics(pred, mouse, target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work","vision","asset","snapshot","video","native"):
        p.add_argument(key, type=Path)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--teachers", type=Path, nargs="+", default=[])
    p.add_argument("--diagnose", action="store_true")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
