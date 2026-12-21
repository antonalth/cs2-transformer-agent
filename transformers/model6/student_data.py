"""Model6.1 matched one-second windows. State is used only to construct training targets."""
import time

import numpy as np
import torch

from .mixed import Mixed, Video, native_labels, replay_status, view_status
from .subset import load_split
from .data import BITS
from .plan import pack
from .policy import labels
from .motion import Motion
from .teacher import load_teacher, state_features
from .render import Renderer
from .random_views import RandomViews

LENGTH = 16


def encoder(path, backbone='s', *, weights=None):
    from transformers import AutoModel
    from .vision import FrozenSmall
    if backbone == 'plus':
        path = '/vision-plus/snapshots/c93d816fc9e567563bc068f01475bec89cc634a6'
    net = AutoModel.from_pretrained(path, local_files_only=True).cuda().eval().requires_grad_(False)
    if weights is not None:
        # FrozenSmall constructs fused projections from the loaded weights.
        net.load_state_dict(weights)
    return FrozenSmall(net)


def cache_file(root, rank, backbone):
    from pathlib import Path
    if Path('/feature-cache').is_dir():
        root = Path('/feature-cache') / root.name
        root.mkdir(exist_ok=True)
    prefix = 'cache' if backbone == 's' else f'cache-{backbone}-'
    return root/f'{prefix}{rank}.pt'


def remove_opponents(state):
    result = state.clone()
    players = result[:, :90].view(-1, 10, 9)
    team = players[:, :, 6]
    players[:, :, 7].masked_fill_(team != team.gather(1, state[:, -1:].long()), 0)
    return result


def occupancy(rgb, background):
    changed = (rgb != background).any(-1)
    return changed.view(-1, 3, 80, 4, 80).sum((2, 4)).flatten(1) >= 4


def targets(teacher, states, actions, live, tiles, source):
    motion, pose, _, _ = state_features(states)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        hidden = teacher.observe(states)
        logits = torch.cat(teacher.chunk(hidden), -1)
        if actions is None:
            actions = teacher.chunk.predict(hidden)
    return dict(actions=actions.float(), live=live, tiles=tiles,
                ego=torch.cat((motion, pose), -1), hidden=hidden.bfloat16(), logits=logits,
                source=torch.full((len(states),), source, device=states.device))


def assemble(parts):
    return {k: torch.cat([d[k] for d in parts]) for k in parts[0]}


def windows(root, count=2, split='train', pov=False, profile='pov'):
    """Uninterrupted 60-second POVs with four native actions per observation."""
    parts = []
    rng = np.random.default_rng(632)
    for demo in load_split(root/'dust31', split):
        choices = demo.windows(960)
        if not len(choices):
            continue
        mouse, keys, _, _ = native_labels(root/'ticks64', demo.sha, demo.tick, demo.ids)
        if pov:
            status = replay_status(root/profile/'status', demo, profile=='character', profile=='viewmodel')
        if count > 2:
            rng.shuffle(choices)
        for start, slot in choices[:4]:
            rows = start + np.arange(960)
            state = demo.pack(rows, np.full_like(rows, slot))
            raw = torch.from_numpy(mouse[rows, slot])
            flags = torch.from_numpy(((keys[rows, slot, :, None] >> np.asarray(BITS, np.uint64)) & 1).astype(bool))
            codes = pack(labels(raw, flags))
            part = state, torch.cat((raw, codes[..., 2:]), -1)
            parts.append((*part, torch.from_numpy(view_status(status,rows,slot))) if pov else part)
            if len(parts) == count:
                return [torch.cat(a).cuda() for a in zip(*parts)]
    if split == 'dev' and parts:
        return [torch.cat(a).cuda() for a in zip(*parts)]
    raise ValueError('insufficient continuous windows')


def split_status(metadata):
    if metadata.shape[-1] not in (6, 16, 20):
        raise ValueError('expected a HUD with optional per-player items')
    rows = metadata.flatten(0, -2)
    return rows[:, :6].contiguous(), rows[:, 6:].contiguous() if rows.shape[1] > 6 else None


def prepare_minutes(args, vision):
    states, actions, *status = windows(args.work, 64, pov=args.pov, profile=args.profile)
    rng = RandomViews(137+args.rank,'cuda') if args.randomize else None
    motion = Motion('cuda', grid=True)
    parts = []
    with Renderer(args.build/'libm6render.so', args.asset, 'de_dust2', 64, backend='optix') as render:
        if args.pov:
            from .pov_display import Display
            display = Display(render, args.work, args.mesh)
        for i in range(args.rank, 64, 4):
            rows = slice(i*960, (i+1)*960)
            if args.pov:
                style = rng.sample(1,64) if rng else None
                frames = []
                for s, m in zip(states[rows].split(64), status[0][rows].split(64), strict=True):
                    hud, items = split_status(m)
                    frames.append(display(render(s, sequence=64, items=items, style=style), extra=hud, style=style))
                rgb = torch.cat(frames)
            else:
                rgb = torch.cat([render(s) for s in states[rows].split(64)])
            patches = torch.cat([vision(x).bfloat16() for x in rgb.split(64)])
            parts.append(dict(patches=patches[None], flow=motion.clip(rgb)[None],
                              actions=actions[rows][None],
                              live=torch.ones((1, 960, 4), dtype=torch.bool, device='cuda'),
                              source=torch.full((1,), 2, device='cuda')))
    save_data(assemble(parts), args.out/f'minutes-{args.backbone}-{args.rank}.pt')


def prepare_recorded(args, vision):
    """Keep complete clips so context comparisons use the very same frame batches."""
    root = args.work
    train = Video(root/'paired_dust/train', root/'ticks64')
    dev = Video(root/'paired_dust/dev')
    if {r[0][0] for r in train.clips} & {r[0][0] for r in dev.clips}:
        raise ValueError('recording split overlap')
    motion = Motion('cuda', grid=True)
    parts = []
    for i in range(args.rank, len(train.clips), 4):
        rgb = torch.tensor(train.rgb[i], device='cuda')
        mouse = torch.tensor(train.mouse[i], device='cuda')
        codes = pack(labels(mouse, torch.tensor(train.keys[i], device='cuda')))
        parts.append(dict(patches=vision(rgb).bfloat16()[None], flow=motion.clip(rgb)[None],
                          actions=torch.cat((mouse, codes[..., 2:]), -1)[None],
                          live=torch.ones((1, 64, 4), device='cuda', dtype=torch.bool),
                          source=torch.full((1,), 3, device='cuda')))
    save_data(assemble(parts), args.out/f'recorded-{args.backbone}-{args.rank}.pt')


@torch.inference_mode()
def prepare(args):
    rank, root = args.rank, args.work
    vision = encoder(args.vision, args.backbone)
    if args.minutes:
        return prepare_minutes(args, vision)
    if args.recorded_only:
        return prepare_recorded(args, vision)
    teacher = None if args.bc_only else load_teacher(root/'teacher/blend6.pt')
    if args.backbone == 'plus':
        from .fast import Vision
        x = torch.randint(0, 256, (8, 240, 320, 3), device='cuda', dtype=torch.uint8)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            torch.testing.assert_close(vision(x), Vision(vision.encoder)(x), rtol=0, atol=0)
        print('S+ exact encoder parity passed')
    motion = Motion('cuda', grid=True)
    stream = Mixed(root/'dust31', root/'paired_dust', 8, 4, 610, rank, 4, root/'ticks64',
                   status=root/args.profile/'status' if args.pov else None, character=args.character, viewmodel=args.viewmodel)
    rng = RandomViews(137+rank,'cuda') if args.randomize else None
    print('dataset', stream.identity, 'encoder parameters', sum(p.numel() for p in vision.encoder.parameters()))
    start = time.monotonic()
    parts = []
    with Renderer(args.build/'libm6render.so', args.asset, 'de_dust2', 1024 if args.pov else 128,
                  backend='optix') as render:
        if args.pov:
            from .pov_display import Display, trace_status
            display = Display(render,root,args.mesh)

        def add(s, a, source, video=None, extra=None):
            state = s.cuda().reshape(-1, LENGTH, 108)
            flat = state.flatten(0, 1).contiguous()
            if video is None:
                sequence = s.size(1) if args.pov else 1
                extra, items = split_status(extra.cuda()) if args.pov else (None, None)
                style = rng.sample(len(s),sequence) if rng else None
                rgb = render(flat, sequence=sequence, items=items, style=style)
                if args.pov:
                    rgb = display(rgb, extra=extra, style=style)
                if teacher is not None:
                    bg = render(remove_opponents(flat), sequence=sequence, items=items, style=style)
                    if args.pov:
                        # Same overlay on the counterfactual, so HUD changes never count as a target.
                        bg = display(bg, extra=extra, reuse=True, style=style)
                    tiles = occupancy(rgb, bg)
            else:
                rgb = video.cuda().reshape(-1, 240, 320, 3)
                # Unknown visibility in real footage, excluded from spatial loss.
                tiles = torch.zeros(len(flat), 12, dtype=torch.bool, device='cuda')
            flow = motion.clip(rgb).view(len(state), LENGTH, -1)
            flow[:, 0].zero_()
            action = a.cuda().reshape(len(state), LENGTH, 4, 12)
            if teacher is None:
                d = dict(actions=action[..., :11].contiguous().float(), live=action[..., 11].bool(),
                         source=torch.full((len(state),), source, device='cuda'))
            else:
                d = targets(teacher, state, action[..., :11].contiguous(), action[..., 11].bool(),
                            tiles.view(len(state), LENGTH, 12), source)
            d.update(patches=vision(rgb).bfloat16().view(len(state), LENGTH, 300, 384), flow=flow)
            parts.append(d)

        for source, (name, count) in enumerate([('native', 640), ('pairs', 128)]):
            trace = torch.load(root/f'teacher/{name}{rank}.pt', weights_only=True, map_location='cpu')
            print(name, trace['seed'], count)
            if args.pov:
                status = trace_status(display,args.build,trace,count,LENGTH,args.character)
            for i in range(0, count, 8):
                add(trace['states'][i:i+8, :LENGTH], trace['actions'][i:i+8, :LENGTH], source,
                    extra=status[i:i+8] if args.pov else None)
        for i in range(12):
            states, video, mouse, keys, *metadata = stream.get(i, include_video_states=True, include_status=args.pov)
            codes = pack(labels(mouse, keys))
            actions = torch.cat((mouse, codes[..., 2:], torch.ones_like(mouse[..., :1])), -1)
            for j in range(0, 8, 2):
                add(states[j:j+2], actions[j:j+2], 2 if j < 4 else 3,
                    None if j < 4 else video[j-4:j-2],
                    metadata[0][j:j+2] if args.pov and j<4 else None)
    data = assemble(parts)
    del parts
    print('cache', rank, data['source'].bincount().tolist(), 'ticks', int(data['live'].sum()),
          'visible frames', None if teacher is None else int((data['tiles'].any(-1) & data['live'].any(-1)).sum()),
          'seconds', time.monotonic()-start)
    save_data(data, cache_file(args.out, rank, args.backbone))


def save_data(data, path):
    if not all(torch.isfinite(v).all() for v in data.values() if v.is_floating_point()):
        raise ValueError('nonfinite training cache')
    tmp = path.with_suffix('.partial')
    torch.save({k: v.cpu() for k, v in data.items()}, tmp)
    tmp.replace(path)
    print('wrote', path)
