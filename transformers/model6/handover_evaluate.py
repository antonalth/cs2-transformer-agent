"""Matched visual handovers in cs2.c. The student never receives demo actions."""

import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from .data import BITS
from .handover_prepare import HISTORY, LEAD, OUT
from .head_bench import BUILD, ASSET, Display, Renderer, StateArena, WORK, ROOT, load
from .plan import pack
from .policy import labels
from .student_data import encoder, split_status
from .student_eval import Actor

MODEL = ROOT / 'runs/full02/final-cooled.pt'
VISION = Path('/vision/snapshots/114c1379950215c8b35dfcd4e90a5c251dde0d32')
BATCH = 64
STEPS = 48


def compile_bridge():
    src = Path(__file__).with_name('handover.cpp')
    subprocess.run(
        [
            'g++',
            '-std=c++17',
            '-Wall',
            '-Wextra',
            '-O2',
            '-I/',
            '-fPIC',
            '-shared',
            str(src),
            '-o',
            '/tmp/bridge.so',
        ],
        check=True,
    )
    bridge = ct.CDLL('/tmp/bridge.so').handover
    bridge.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2
    return bridge


def prepare(env, bridge, scenes, metadata, status, seed):
    r = env.renderer
    # Render each prefix in temporal order. The overlapping last pair allows
    # the replay renderer to compute velocity for both players at handover.
    frames = torch.empty((HISTORY + 1, BATCH, 240, 320, 3), dtype=torch.uint8, device='cuda')
    source = torch.empty_like(r.env)
    for lane in range(BATCH):
        for end in (64, 128, 129):
            start = end - 64 if end <= 128 else end - 2
            hud, items = split_status(metadata[lane, start:end])
            batch = r(scenes[lane, start:end], sequence=end - start, items=items)
            rgb = env.display(batch, extra=hud)
            if end <= 128:
                frames[start:end, lane].copy_(rgb)
            else:
                frames[HISTORY, lane].copy_(rgb[-1])
                source[lane].copy_(r.env[1])
    env.reset(seed, 0)
    state, scene = r.env.cpu(), source.cpu()
    assert status.dtype == np.int32 and status.flags.c_contiguous and status.shape == (BATCH, 10, 11)
    rc = bridge(state.data_ptr(), scene.data_ptr(), status.ctypes.data, BATCH, state.size(1))
    if rc:
        raise ValueError(f'bad handover state {rc}')
    r.env.copy_(state)
    pose = env.observe()[:, :18].view(BATCH, 2, 9)
    players = scenes[:, HISTORY, :90].reshape(BATCH, 10, 9)
    slot = scenes[:, HISTORY, 107].long()
    idx = torch.arange(BATCH, device='cuda')
    other = ((players[..., 7] > 0) & (torch.arange(10, device='cuda') != slot[:, None])).int().argmax(1)
    torch.testing.assert_close(pose[:, 0], players[idx, slot], rtol=0, atol=0)
    torch.testing.assert_close(pose[:, 1], players[idx, other], rtol=0, atol=0)
    diff = (env.view().float() - frames[-1]).abs().mean((1, 2, 3))
    return frames[:-1], diff


def restore(env, state):
    env.renderer.env.copy_(state[0])
    env.stats.copy_(state[1])


def snapshot(env):
    return env.renderer.env.clone(), env.stats.clone(), env.view().clone()


def evaluate(env, actor, start, history, name, valid):
    restore(env, start)
    if name not in ('idle', 'native'):
        actor.reset.fill_(True)
        n = {'cold': 0, 'previous': 1, 'quarter': 4, 'warm': len(history)}[name]
        for image in history[len(history) - n :]:
            env.rgb.copy_(image)
            actor.decide()
    # Only observations from the live branch are used beyond this point.
    initial = env.view()
    assert torch.equal(initial, start[2])
    if not torch.equal(env.renderer.env, start[0]):
        raise ValueError('initial state mismatch')
    prev = env.stats[:, 0].clone()
    live = valid.clone()
    action_trace, images = [], []
    for frame in range(STEPS):
        if name == 'native':
            act = env.reference(env.idle, 7)[..., :11]
        elif name == 'idle':
            act = env.idle
            env.advance(act)
        else:
            if frame:
                env.view()
            if name in ('cold', 'warm') and frame < 32:
                images.append(env.rgb.clone())
            act = actor.decide()[0]
            if frame == 0:
                assert (actor.cache[1] == n + 1).all().item()
            env.advance(act)
        action_trace.append(act.clone())
        if (frame + 1) % 8 == 0 and env.stats[:, 5].bool().all().item():
            break
    stats = env.stats.clone()
    count = (stats[:, 0] - prev).long()
    assert ((count > 0) == live).all() and torch.isfinite(stats).all()
    act = torch.stack(action_trace, 1).flatten(1, 2)
    mask = torch.arange(act.size(1), device='cuda')[None, :] < count[:, None]
    act.masked_fill_(~mask[..., None], 0)
    assert torch.isfinite(act).all()
    camera = act[:, :, :2].abs().sum(2)
    pressed = act[:, :, 9] > 0
    data = torch.stack(
        (
            count,
            stats[:, 6],
            stats[:, 7],
            camera.sum(1),
            camera[:, :16].sum(1),
            pressed.any(1),
            pressed[:, :16].any(1),
            (act[:, :, 2:4] != 0).any(2).sum(1),
            stats[:, 5],
            camera[:, :4].sum(1),
            camera[:, 16:32].sum(1),
            camera[:, 32:64].sum(1),
            camera[:, 64:128].sum(1),
        ),
        1,
    )
    return data.cpu().numpy(), (torch.stack(images, 1).cpu().numpy() if images else None), act.cpu().numpy()


def batch(env, actor, bridge, batch_data, offset, real):
    scene, hud, status, mouse, buttons = batch_data
    scene, hud = torch.from_numpy(scene).cuda(), torch.from_numpy(hud).cuda()
    frames, diff = prepare(env, bridge, scene, hud, status, 6100 + offset)
    # Native recorded controls are used only for the optional 250 ms physics lead-in.
    raw = torch.from_numpy(mouse[:, HISTORY : HISTORY + LEAD]).cuda()
    keys = ((buttons[:, HISTORY : HISTORY + LEAD, :, None] >> np.asarray(BITS, np.uint64)) & 1).astype(bool)
    target = pack(labels(raw, torch.from_numpy(keys).cuda()))
    controls = torch.cat((raw, target[..., 2:]), -1).contiguous()
    direct = snapshot(env)
    lead_images = []
    for u in controls.unbind(1):
        lead_images.append(env.view().clone())
        env.advance(u.contiguous())
    lead = snapshot(env)
    data = {'diff': diff.cpu().numpy()[:real]}
    for prefix, start, history in [
        ('demo', direct, frames),
        ('human', lead, torch.cat([frames, torch.stack(lead_images)])),
    ]:
        valid = ~start[1][:, 5].bool()
        data[prefix + '_valid'] = valid.cpu().numpy()[:real]
        data[prefix + '_sha'] = np.array(
            [hashlib.sha256(v.tobytes()).hexdigest() for v in start[0].cpu().numpy()[:real]]
        )
        outputs = {}
        for name in ('cold', 'previous', 'quarter', 'warm', 'idle', 'native'):
            stats, images, act = evaluate(env, actor, start, history, name, valid)
            data[prefix + '_' + name] = stats[:real]
            keep = valid.cpu().numpy()[:real]
            print(
                offset,
                prefix,
                name,
                keep.sum(),
                'wins',
                stats[:real, 1][keep].sum(),
                'primary',
                stats[:real, 5][keep].sum(),
                'camera250',
                stats[:real, 4][keep].mean(),
                flush=True,
            )
            if images is not None:
                outputs[name] = (images, act)
        if prefix == 'human':
            # Small unselected preview pool. No filtering by prediction or outcome.
            for lane in range(min(real, 16)):
                if not valid[lane].item():
                    continue
                np.savez(
                    OUT / f'example-{lane+offset}.npz',
                    history=history[-48:, lane].cpu().numpy(),
                    **{name: images[lane] for name, (images, _) in outputs.items()},
                    **{name + '_act': act[lane] for name, (_, act) in outputs.items()},
                )
    return data


@torch.no_grad()
def main():
    bridge = compile_bridge()
    with np.load(OUT / 'duels.npz') as z:
        info = json.loads(str(z['info']))
        arrays = [z[k] for k in ('scene', 'hud', 'status', 'mouse', 'buttons')]
    n = len(info)
    net = load(MODEL).requires_grad_(False)
    for block in net.blocks:
        block.packed_decode = True
    with Renderer(BUILD / 'libm6render.so', ASSET, 'de_dust2', BATCH, backend='optix') as r:
        env = StateArena(r, BUILD / 'libm6sim.so', vary=True)
        env.display = Display(r, WORK, mesh=True)
        env.check_state(6100)
        env.verify(6100)
        actor = Actor(net, encoder(VISION), env.rgb)
        pieces = []
        for start in range(0, n, BATCH):
            idx = np.minimum(np.arange(start, start + BATCH), n - 1)
            part = batch(env, actor, bridge, [x[idx] for x in arrays], start, min(BATCH, n - start))
            pieces.append(part)
        np.savez(
            OUT / 'run.npz',
            info=json.dumps(info),
            model_sha=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            **{k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]},
        )
        (OUT / 'run.npz').replace(OUT / 'results.npz')
    print('done', n, torch.cuda.max_memory_allocated() / 1e9, 'GB')


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
