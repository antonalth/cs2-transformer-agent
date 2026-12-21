"""GPU-resident matched training with a graph-captured optimizer step."""
import time
from dataclasses import replace

import torch

from .benchmark import report
from .fast import capture
from .student_model import Student, VARIANTS
from .student_data import cache_file


def load_data(paths):
    shards = [torch.load(p, map_location='cpu', mmap=True, weights_only=True) for p in paths]
    total = sum(len(d['source']) for d in shards)
    data = {}
    for key, x in shards[0].items():
        buf = x.new_empty((total, *x.shape[1:]), device='cuda')
        offset = 0
        for shard in shards:
            part = shard[key]
            buf[offset:offset+len(part)].copy_(part)
            offset += len(part)
        data[key] = buf
    return data


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    model = Student(checkpoint['variant'], checkpoint.get('size', 'small'))
    model.backbone = checkpoint.get('backbone', 's')
    if checkpoint.get('demo_window'):
        model.c = replace(model.c, context=checkpoint['demo_window'])
    model.load_state_dict(checkpoint['policy'])
    return model.cuda().eval()


def split_clips(batch, length):
    """Split only the sampled batch. Zero any motion crossing the new boundaries."""
    if not length or length == batch['flow'].size(1):
        return batch
    factor = batch['flow'].size(1)//length
    result = {k: v.reshape(-1, length, *v.shape[2:]) for k, v in batch.items() if k != 'source'}
    result['source'] = batch['source'].repeat_interleave(factor)
    result['flow'][:, 0].zero_()
    return result


def train(args):
    milestones = {n: f'{args.name}-step{n}' for n in args.save_at}
    for name in [*milestones.values(), args.name]:
        if (args.out/f'{name}.pt').exists():
            raise FileExistsError(f'checkpoint already exists: {name}')
    torch.manual_seed(args.seed)
    if args.init:
        model = load(args.out/f'{args.init}.pt').train()
    else:
        model = Student(args.variant, args.size).cuda()
        model.backbone = args.backbone
        # The extra regional module changes RNG consumption. Match the direct head across arms.
        torch.manual_seed(args.seed+1)
        for layer in model.chunk.net:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
    paths = [cache_file(args.out, i, model.backbone) for i in range(4)]
    if args.demo_window:
        model.c = replace(model.c, context=args.demo_window)
        paths = [args.out/f'minutes-{model.backbone}-{i}.pt' for i in range(4)]
    if args.real_window:
        paths = [args.out/f'recorded-{model.backbone}-{i}.pt' for i in range(4)]
    if args.dagger:
        if not args.init:
            raise ValueError('supply the collecting checkpoint')
        paths.extend(args.out/f'{args.init}-roll{i}.pt' for i in range(4))
    data = load_data(paths)
    if model.variant >= 2 and 'tiles' not in data:
        raise ValueError('perception variants require a cache prepared without --bc-only')
    source = data['source']
    base = int((source < 4).sum())
    if not (source[:base] < 4).all() or args.dagger and len(source) == base:
        raise ValueError('unexpected cache order')
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True, capturable=True)
    index = torch.empty(args.batch, device='cuda', dtype=torch.long)

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            batch = {k: v.index_select(0, index) for k, v in data.items()}
            losses = model.losses(split_clips(batch, args.real_window or args.demo_window), args.turn_weight)
            loss = losses.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return losses.detach()

    rng = torch.Generator(device='cuda').manual_seed(args.seed)
    # Keep the first 1,600 batches identical to the pilot. Changing the shape
    # of a single CUDA randint call can change how its threads consume the RNG.
    indices = torch.cat([torch.randint(base, (min(1600, args.steps-i), args.batch),
                                       device='cuda', generator=rng)
                         for i in range(0, args.steps, 1600)])
    if args.dagger:
        n = round(args.batch*args.dagger)
        if not 0 < n < args.batch:
            raise ValueError('invalid aggregation fraction')
        indices[:, :n].random_(base, len(source), generator=rng)
    stats = torch.empty(args.steps, 3, device='cuda')
    meta = dict(model=args.name, variant=model.variant, arch=VARIANTS[model.variant], seed=args.seed,
                size=model.size, turn_weight=args.turn_weight, backbone=model.backbone,
                mesh=args.mesh, character=args.character, viewmodel=args.viewmodel, randomized_training=args.randomize,
                real_window=args.real_window, demo_window=args.demo_window,
                init=args.init, dagger=args.dagger, steps=args.steps, lr=args.lr, batch=args.batch,
                parameters=sum(p.numel() for p in model.parameters()), sources=source.bincount().tolist())
    print(meta)
    def save(name, completed):
        state = dict(meta, model=name, steps=completed, policy=model.state_dict())
        with (args.out/f'{name}.pt').open('xb') as f:
            torch.save(state, f)

    snapshot_seconds = 0.
    warm = 12
    if args.steps <= warm:
        raise ValueError('need steps after graph warmup')
    for step in range(args.steps):
        index.copy_(indices[step])
        if step == warm:
            graph = capture(update)
            torch.cuda.synchronize()
            start = time.perf_counter()
        stats[step].copy_(update() if step < warm else graph())
        if (step+1) % 400 == 0:
            print(step+1, stats[step-49:step+1].mean(0).tolist())
        if step+1 in milestones:
            torch.cuda.synchronize()
            started = time.perf_counter()
            if not stats[:step+1].isfinite().all() or opt.state[next(model.parameters())]['step'].item() != step+1:
                raise RuntimeError('invalid intermediate updates')
            name = milestones[step+1]
            save(name, step+1)
            report(stage='snapshot', model=name, steps=step+1, seed=args.seed,
                   last=stats[max(0,step-39):step+1].mean(0).tolist())
            if step >= warm:
                snapshot_seconds += time.perf_counter()-started
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start-snapshot_seconds
    if not stats.isfinite().all() or opt.state[next(model.parameters())]['step'].item() != args.steps:
        raise RuntimeError('invalid updates')
    report(stage='train', **meta, seconds=elapsed, fps=(args.steps-warm)*args.batch*data['flow'].size(1)/elapsed,
           peak_gb=torch.cuda.max_memory_allocated()/1e9, first=stats[:40].mean(0).tolist(),
           last=stats[-40:].mean(0).tolist())
    save(args.name, args.steps)
