"""One causal RGB actor for real video, live simulation and on-policy data collection."""
import hashlib
from copy import copy
from dataclasses import replace
import time

import numpy as np
import torch

from .benchmark import report
from .decoder import Decoder
from .fast import capture
from .loop import summary
from .mixed import Video
from .motion import Motion
from .plan import pack
from .policy import labels
from .render import Renderer
from .student_data import LENGTH, assemble, encoder, save_data, targets
from .student_train import load
from .teacher import load_teacher
from .teacher_loop import StateArena
from .teacher_score import score_prediction


class Actor:
    def __init__(self, model, vision, rgb, shuffle=None, *, decoder=Decoder(temp=0.)):
        self.model, self.vision, self.rgb = model, vision, rgb
        self.decoder = decoder
        self.shuffle = shuffle
        self.cache = model.new_cache(len(rgb), torch.bfloat16)
        self.motion = Motion(rgb.device, len(rgb), grid=True)
        self.reset = torch.ones(len(rgb), dtype=torch.bool, device=rgb.device)
        for _ in range(5):
            self.step()
        self.decide = capture(self.step)

    def step(self):
        flow = self.motion.live(self.rgb, self.reset)
        patches = self.vision(self.rgb).bfloat16()
        # A fixed cyclic shift keeps the donor stream temporally coherent.
        if self.shuffle in ('patches', 'both'):
            patches = patches.roll(1, 0)
        if self.shuffle in ('flow', 'both'):
            flow = flow.roll(1, 0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h, _ = self.model.features(patches[:, None], flow, self.cache, self.reset)
            if not self.decoder.temp:
                action = self.model.chunk.predict(h, self.decoder)
        if self.decoder.temp:
            action = self.model.chunk.predict(h.float(), self.decoder)
        self.reset.zero_()
        return action[:, 0].contiguous(), patches, flow[:, 0]


def latency(args, actor):
    """Time one stream, including the device copy into the graph but excluding decoding."""
    if len(actor.rgb) != 1:
        raise ValueError('latency requires one lane')
    clips = Video(args.work/'paired_dust/dev')
    clips_gpu = torch.tensor(clips.rgb[:16], device='cuda')
    times = []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(65)]
    for event in events:
        event.record()
    for clip in clips_gpu:
        actor.reset.fill_(True)
        events[0].record()
        for i, frame in enumerate(clip):
            actor.rgb[0].copy_(frame)
            actor.decide()
            events[i+1].record()
        events[-1].synchronize()
        times.extend(a.elapsed_time(b) for a, b in zip(events, events[1:]))
    report(stage='latency', model=args.name, frames=len(times), milliseconds=np.mean(times),
           p50=np.median(times), p95=np.percentile(times, 95))


def paired_frames(args, clips, renderer, display):
    """Render the exact development POVs once. No label or recording enters the renderer."""
    digest = hashlib.sha256((args.work/'paired_dust/dev/clips.json').read_bytes()).hexdigest()
    with np.load(args.work/'viewmodel/dev.npz', allow_pickle=False) as data:
        if data['digest'].item() != digest:
            raise ValueError('stale status cache')
        items = torch.tensor(data['items'], device=renderer.device)
        hud = torch.tensor(data['status'], device=renderer.device)
    states = torch.tensor(clips.states, device=renderer.device)
    frames = torch.empty(clips.rgb.shape, device=renderer.device, dtype=torch.uint8)
    for i, sequence in enumerate(states):
        rgb = renderer(sequence, sequence=len(sequence), items=items[i])
        frames[i].copy_(display(rgb, extra=hud[i]))
    return frames


def validation_loss(model, patches, flows, raw, target):
    """Unweighted cloning loss with the same independent 16-frame windows as mixed BC."""
    def windows(frames):
        x = torch.stack(frames, 1)
        return x.reshape(-1, LENGTH, *x.shape[2:])
    flow = windows(flows)
    flow[:, 0].zero_()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=raw.is_cuda):
        hidden, _ = model.features(windows(patches), flow)
        mouse = raw.reshape(-1, LENGTH, 4, 2)
        live = torch.ones_like(mouse[..., 0], dtype=torch.bool)
        return model.chunk.loss(hidden, mouse, target.reshape(-1, LENGTH, 4, 11), live)


def recorded(args, actor, clips, rendered=None):
    n = len(actor.rgb)
    if args.shuffle and len(clips.clips) % n:
        raise ValueError('permutation needs complete batches')
    predictions = []
    raw = torch.tensor(clips.mouse, device='cuda')
    keys = torch.tensor(clips.keys, device='cuda')
    target = pack(labels(raw, keys))
    losses = []
    seconds = 0.
    for i in range(0, len(clips.clips), n):
        rgb = torch.tensor(clips.rgb[i:i+n], device='cuda') if rendered is None else rendered[i:i+n]
        batch = rgb.transpose(0, 1).contiguous()
        actor.reset.fill_(True)
        rows, patches, flows = [], [], []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for frame in batch:
            actor.rgb[:len(frame)].copy_(frame)
            actions, patch, flow = actor.decide()
            rows.append(actions[:len(frame)].clone())
            if args.paired:
                # Graph outputs are reused at the next observation.
                patches.append(patch[:len(frame)].clone())
                flows.append(flow[:len(frame)].clone())
        predictions.append(torch.stack(rows, 1))
        torch.cuda.synchronize()
        seconds += time.perf_counter()-start
        if args.paired:
            loss = validation_loss(actor.model, patches, flows, raw[i:i+n], target[i:i+n])
            losses.append(loss.item()*len(rgb))
    pred = torch.cat(predictions)
    if not torch.isfinite(pred).all():
        raise ValueError('invalid predictions')
    extra = dict(validation_bc=sum(losses)/len(pred)) if losses else {}
    score_prediction(pred, raw, target, source='recorded' if rendered is None else 'rendered', model=args.name,
                     **extra,
                     clips=len(pred), matches=len({r[0][0] for r in clips.clips}),
                     fps=pred.size(0)*pred.size(1)/seconds, lanes=n, shuffle=args.shuffle)


def benchmark(args, actor, env):
    for mode in args.modes:
        stats, starts = [], hashlib.sha256()
        total, seconds = 0, 0.
        for j in range(args.batches):
            env.reset(args.seed+j, mode)
            starts.update(env.observe().cpu().numpy().tobytes())
            actor.reset.fill_(True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for t in range(args.frames):
                env.view()
                env.advance(actor.decide()[0])
                if (t+1) % 16 == 0 and env.stats[:, 5].bool().all().item():
                    break
            stats.append(env.stats.cpu().numpy().astype(float))
            seconds += time.perf_counter()-start
            total += (t+1)*env.n
        stats = np.concatenate(stats)
        if not np.isfinite(stats).all() or not (stats[:, 0] > 0).all():
            raise ValueError('invalid simulator statistics')
        tag = f'-{args.shuffle}' if args.shuffle else ''
        if args.omit:
            tag += f'-omit-{args.omit}'
        if args.context_seconds != 4 or args.packed:
            tag += f'-{args.context_seconds}s' + ('-packed' if args.packed else '')
        np.save(args.out/f'{args.name}-{args.seed}-{mode}{tag}.npy', stats, allow_pickle=False)
        report(stage='loop', model=args.name, mode=mode, seed=args.seed, frames=args.frames,
               lanes=env.n, starts=starts.hexdigest(), shuffle=args.shuffle, seconds=seconds, fps=total/seconds,
               context_seconds=args.context_seconds, packed=args.packed, pov=args.pov, omit=args.omit,
               mesh=args.mesh, character=args.character, viewmodel=args.viewmodel, randomized_training=args.randomize,
               live_fps=stats[:, 0].sum()/4/seconds, **summary(stats))


def collect(args, actor, env):
    teacher = load_teacher(args.work/'teacher/blend6.pt', args.seed)
    parts = []
    for j in range(args.batches):
        env.reset(args.seed+args.rank*args.batches+j, 0)
        actor.reset.fill_(True)
        states, patches, flows, masks = [], [], [], []
        for _ in range(LENGTH):
            states.append(env.observe().clone())
            ticks = env.stats[:, 0].clone()
            env.view()
            action, patch, flow = actor.decide()
            patches.append(patch.clone())
            flows.append(flow.clone())
            env.advance(action)
            masks.append((env.stats[:, 0]-ticks)[:, None] > torch.arange(4, device='cuda'))
        # Query the frozen, causal teacher after the rollout. It never drives the simulator.
        s = torch.stack(states, 1)
        live = torch.stack(masks, 1)
        if (live.flatten(1).int().diff(dim=1) > 0).any() or not live[:, 0, 0].all():
            raise ValueError('expected nonempty live prefix')
        d = targets(teacher, s, None, live, s.new_zeros(env.n, LENGTH, 12, dtype=torch.bool), 4)
        d.update(patches=torch.stack(patches, 1), flow=torch.stack(flows, 1))
        parts.append(d)
    data = assemble(parts)
    save_data(data, args.out/f'{args.name}-roll{args.rank}.pt')
    report(stage='collect', model=args.name, seed=args.seed+args.rank*args.batches,
           batches=args.batches, episodes=len(data['source']), ticks=int(data['live'].sum()))


@torch.inference_mode()
def evaluate(args):
    folder = args.out.parent if args.base_checkpoint else args.out
    if args.mesh_checkpoint:
        folder = args.out.parent/('mesh-random' if args.randomize else 'mesh')
    if args.character_checkpoint:
        folder = args.out.parent/('character-random' if args.randomize else 'character')
    model = load(folder/f'{args.name}.pt')
    if not args.context_seconds:
        args.context_seconds = model.c.context//16
    model.c = replace(model.c, context=16*args.context_seconds)
    for block in model.blocks:
        block.packed_decode = args.packed
    vision = encoder(args.vision, model.backbone)
    if args.stage == 'latency':
        rgb = torch.zeros(1, 240, 320, 3, device='cuda', dtype=torch.uint8)
        latency(args, Actor(model, vision, rgb))
        return
    build = args.build
    with Renderer(build/'libm6render.so', args.asset, 'de_dust2', args.lanes, backend='optix') as renderer:
        env = StateArena(renderer, build/'libm6sim.so', vary=True)
        if args.pov and args.omit != 'compositor':
            from .pov_display import Display
            from functools import partial
            display = Display(renderer, args.work, args.mesh)
            if args.omit == 'foreground':
                if args.viewmodel:
                    renderer.lib.m6_set_viewmodel(0)
                else:
                    display.atlas[0].zero_()
            elif args.omit == 'hud':
                for sprite in display.atlas[1:]:
                    sprite.zero_()
            env.display = partial(display, filtering=args.omit != 'filter')
        env.check_state(args.seed)
        env.verify(args.seed)
        actor = Actor(model, vision, env.rgb, args.shuffle)
        if args.stage == 'record':
            from .student_record import record
            return record(args, actor, env)
        if args.stage == 'collect':
            collect(args, actor, env)
        else:
            if not args.skip_video:
                clips = Video(args.work/'paired_dust/dev', args.work/'ticks64')
                if args.paired:
                    rendered = paired_frames(args, clips, renderer, display)
            for name in [args.name, *args.also_eval]:
                run = copy(args)
                run.name = name
                if name != args.name:
                    other = load(folder/f'{name}.pt')
                    if (other.variant, other.size, other.backbone) != (model.variant, model.size, model.backbone):
                        raise ValueError('also-eval requires matching architectures')
                    # Preserve the parameter addresses used by the captured graph.
                    model.load_state_dict(other.state_dict())
                    del other
                if not args.skip_video:
                    recorded(run, actor, clips)
                    if args.paired:
                        recorded(run, actor, clips, rendered)
                benchmark(run, actor, env)
