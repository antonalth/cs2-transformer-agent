"""Score greedy policies on identical clips, including self-fed control histories."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .bc import scene_batch
from .benchmark import report
from .mixed import Video, native_labels
from .motion import Motion
from .mouse import DECODERS
from .policy import Config, HISTORY_DIM, Policy, action_features, degrees, greedy, labels, previous_actions
from .render import Renderer
from .subset import load_split


def predict(policy, x, target, feedback, motion=None):
    b, t = x.shape[:2]
    audio = x.new_zeros(b, t, 2, 1500)
    present = torch.zeros(b, t, dtype=torch.bool, device=x.device)
    if feedback != "self":
        history = previous_actions(target) if feedback == "teacher" else None
        return greedy(policy(x, audio, present, history=history, motion=motion))
    cache = policy.new_cache(b, torch.bfloat16 if x.is_cuda else x.dtype)
    history = x.new_zeros(b, 1, HISTORY_DIM)
    outputs = []
    for i in range(t):
        actions = greedy(policy(x[:, i:i+1], audio[:, i:i+1], present[:, i:i+1],
                                cache=cache, history=history,
                                motion=None if motion is None else motion[:, i:i+1]))
        outputs.append(actions)
        history = action_features(actions)
    return tuple(torch.cat(group, dim=1) for group in zip(*outputs))


def mouse_predictions(policy, x, target, motion):
    """Re-use the observation pass. Only the likelihood gets human X as input."""
    if policy.c.history:
        raise ValueError("use the self-fed score for policies with history")
    b, t = x.shape[:2]
    h = policy.observe(x, x.new_zeros(b, t, 2, 1500),
                       torch.zeros(b, t, dtype=torch.bool, device=x.device), motion=motion)
    teacher = policy.actions(h, target[0])
    nll = -sum(logits.float().log_softmax(-1).gather(-1, a[..., None]).squeeze(-1)
               for logits, a in zip(teacher[:2], target[:2], strict=True))
    for rule in DECODERS:
        pred = greedy(policy.actions(h, decoder=rule), rule)
        yield rule, (*pred, nll)


def mouse_metrics(pred, raw, nll, matches=None):
    """Use all mouse slots after the first observation, including ambiguous keyboard inputs."""
    human = raw[:, 1:].float()
    estimate = degrees(torch.stack(pred[:2], -1)[:, 1:])
    error = (human-estimate).abs()

    def average(x):
        return x.float().mean().item() if x.numel() else None

    turning = human.abs() >= 1
    correct = human.sign() == estimate.sign()

    def horizon(x):
        # Absolute accumulated angular error over eight slots at 32 Hz.
        return average(x.flatten(1, 2).unfold(1, 8, 2).sum(-1).abs())

    per_clip = error.mean((1, 2, 3))
    zero = human.abs().mean((1, 2, 3))
    by_match = {}
    if matches is not None:
        pairs = torch.stack((per_clip, zero), -1).cpu().numpy()
        for match in sorted(set(matches)):
            by_match[match] = pairs[np.asarray(matches) == match].mean(0).tolist()
    return dict(raw_mae=average(error), raw_zero=average(human.abs()), nll_xy=average(nll[:, 1:]),
                raw_x=average(error[..., 0]), raw_y=average(error[..., 1]),
                first_slot=average(error[:, :, 0]), second_slot=average(error[:, :, 1]),
                turn_sign=average(correct[turning]), turn_mae=average(error[turning]),
                idle_mae=average(error[human == 0]), drift_250ms=horizon(human-estimate),
                zero_250ms=horizon(human), match_mae_and_zero=by_match,
                clips_better=average(per_clip < zero))


def metrics(pred, target):
    a, b = target[2:4]
    px, py = pred[2:4]
    last_a, last_b = (v.roll(1, 1)[:, :, -1:] for v in (a, b))
    valid = (a < 3) & (b < 3)
    valid[:, 0] = False
    known = valid & (last_a < 3) & (last_b < 3)
    changed = (a != last_a) | (b != last_b)
    hit = (a == px) & (b == py)

    def rate(x, mask):
        return x[mask].float().mean().item() if mask.any() else None

    def run_ms(x, y):
        # Include stationary periods. Break runs at ambiguous slots and clip boundaries.
        joint = (4*x+y).flatten(1)
        mask = valid.flatten(1)
        starts = mask.clone()
        starts[:, 1:] &= ~mask[:, :-1] | (joint[:, 1:] != joint[:, :-1])
        return (1000/32 * mask.sum()/starts.sum()).item() if starts.any() else None

    ref, estimate = target[4][valid], pred[4][valid]
    positives = ref.sum() + estimate.sum()
    mouse = torch.stack(target[:2], -1)[valid]
    output = torch.stack(pred[:2], -1)[valid]
    moving = mouse != 16
    error = (degrees(mouse) - degrees(output)).abs()
    return dict(slots=valid.sum().item(), changes=(known & changed).sum().item(),
                movement=rate(hit, valid), transition=rate(hit, known & changed),
                hold=rate(hit, known & ~changed), repeat_baseline=rate(~changed, valid),
                run_ms=run_ms(px, py), human_run_ms=run_ms(a, b),
                button_micro_f1=(2*(ref & estimate).sum()/positives).item() if positives else None,
                mouse_mae=error.mean().item() if error.numel() else None,
                zero_mae=degrees(mouse).abs().mean().item() if mouse.numel() else None,
                moving_sign=rate((mouse-16).sign() == (output-16).sign(), moving),
                false_motion=rate(output != 16, ~moving),
                predicted_motion=rate(output != 16, torch.ones_like(moving)),
                x_bin=rate(pred[0] == target[0], valid), y_bin=rate(pred[1] == target[1], valid),
                x_nonzero=rate(pred[0] == target[0], valid & (target[0] != 16)),
                y_nonzero=rate(pred[1] == target[1], valid & (target[1] != 16)))


def inputs(snapshot, video, n, native=None):
    replay = []
    matches = []
    rng = np.random.default_rng(42)
    for demo in load_split(snapshot, "dev"):
        if native:
            demo.mouse, demo.buttons, _, _ = native_labels(native, demo.sha, demo.tick, demo.ids)
        w = demo.windows(64)
        batch, _ = scene_batch(demo, w[rng.permutation(len(w))[:n]], 64)
        replay.append((batch[0], batch[3], batch[4]))
        matches.extend([demo.sha]*len(batch[0]))
    states, mouse, keys = [torch.cat(a) for a in zip(*replay)]
    yield "opencs2", states, mouse, keys, matches
    cache = Video(video / "dev", native)
    m, k = torch.tensor(cache.mouse), torch.tensor(cache.keys)
    matches = [row[0][0] for row in cache.clips]
    yield "local_render", torch.tensor(cache.states), m, k, matches
    yield "local_video", cache.rgb, m, k, matches


@torch.inference_mode()
def run(args):
    from transformers import AutoModel
    from .vision import FrozenSmall
    vision = FrozenSmall(AutoModel.from_pretrained(args.vision, local_files_only=True).cuda().eval())
    models = {}
    for path in args.checkpoints:
        data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if data.get("run", {}).get("plan_ticks"):
            raise ValueError("use plan-score for the autoregressive decoder")
        policy = Policy(Config(**data.get("run", {}).get("config", {})))
        policy.load_state_dict(data["policy"])
        models[str(path)] = policy.cuda().eval()
        del data
    grid = any(p.c.grid for p in models.values())
    flow = Motion("cuda", grid=grid) if any(p.c.motion for p in models.values()) else None
    with Renderer(args.work / "build/libm6render.so", args.asset, "de_dust2", 64, backend="optix") as render:
        for mode, observations, mouse, keys, matches in inputs(args.snapshot, args.video, args.clips):
            target = labels(mouse.cuda(), keys.cuda())
            def encode(row):
                rgb = render(row.cuda()) if mode != "local_video" else torch.tensor(row, device="cuda")
                return vision(rgb), flow.clip(rgb) if flow else None
            # Keep GPU memory independent of the number of validation demos.
            results = {}
            for start in range(0, len(observations), 32):
                part = slice(start, start+32)
                patches, cues = zip(*(encode(row) for row in observations[part]))
                x = torch.stack(patches)
                del patches
                cue = torch.stack(cues) if flow else None
                for name, model in models.items():
                    motion = cue[..., -model.c.motion_dim:] if model.c.motion else None
                    actions = tuple(y[part] for y in target)
                    if args.mouse:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            for rule, pred in mouse_predictions(model, x, actions, motion):
                                results.setdefault((name, rule), []).append(pred)
                        continue
                    for feedback in (("self", "teacher") if model.c.history else ("none",)):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pred = predict(model, x, actions, feedback, motion)
                        results.setdefault((name, feedback), []).append(pred)
                del x
            for (name, feedback), outputs in results.items():
                pred = tuple(torch.cat(group) for group in zip(*outputs, strict=True))
                if args.mouse:
                    report(stage="mouse", model=name, source=mode, clips=len(observations),
                           decoder=feedback, **metrics(pred[:5], target),
                           **mouse_metrics(pred[:5], mouse.cuda(), pred[5], matches))
                else:
                    report(stage="score", model=name, source=mode, clips=len(observations),
                           feedback=feedback, **metrics(pred, target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("vision", type=Path)
    p.add_argument("asset", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--clips", type=int, default=32, help="windows per OpenCS2 dev demo")
    p.add_argument("--mouse", action="store_true", help="compare deterministic decoders on raw angles")
    run(p.parse_args())
