"""Record an uninterrupted episode with the trainer's actual Rollout.collect."""
import argparse
from dataclasses import asdict
import hashlib
import json

import av
import numpy as np
import torch

from .rl_dm_eval import MIB, check_free
from .rl_pilot import ASSET, OUT, Renderer
from .rl_suite import digest
from .rl_team import DM_ARMS, Rollout
from .round_env import load_scenes
from .round_policy import DECODER, checkpoint_path
from .team_env import TEAM_BUILD, TeamWorlds, PRIORS
from .team_policy import Network, Actor
from .team_rewards import prior_tables


def choose(records, dm):
    """Keep cameras fixed throughout. Prefer one interaction and typical deaths in DM."""
    seen, damage, _, kills, deaths, active = records.sum(0).T
    ids = list(range(len(seen)))
    if dm:
        primary = min(ids, key=lambda i: (kills[i] == 0, damage[i] == 0,
                                          abs(deaths[i]-np.median(deaths)), i))
    else:
        primary = max(ids, key=lambda i: (active[i], seen[i]))
    ids.remove(primary)
    return [primary] + sorted(ids, key=lambda i: (-active[i], -seen[i]))[:2]


@torch.no_grad()
def record(checkpoint, cfg, dm, seconds):
    seats = cfg.get('dm_seats', 15) if dm else 5
    torch.manual_seed(cfg['seed'])
    torch.cuda.set_per_process_memory_fraction(1280*MIB/torch.cuda.get_device_properties(0).total_memory)
    check_free('startup', 4608)
    frames = np.empty((seconds*16, seats, 240, 320, 3), np.uint8)
    inputs, records, events = [], [], []
    length = 0

    def capture(rgb, actions, activity, outcome):
        nonlocal length
        terminal = outcome[:, 0].cpu().numpy()
        stops = np.flatnonzero(terminal[:, 0, 1])
        n = int(stops[0])+1 if len(stops) else len(terminal)
        frames[length:length+n] = rgb[:, :n].cpu().numpy().swapaxes(0, 1)
        inputs.append(actions[:, :n].cpu().numpy().swapaxes(0, 1))
        records.append(activity[:n])
        events.append(terminal[:n])
        length += n

    with Renderer(TEAM_BUILD/'libeval.so', ASSET, 'de_dust2', seats, backend='optix') as renderer:
        env = TeamWorlds(renderer, load_scenes(), 1, dm=dm, seats=seats, inplace=True,
                         radius=cfg['radius'] if dm else 0, spacing=cfg.get('dm_spacing', 0) if dm else 0,
                         reaction=cfg.get('dm_reaction', 0) if dm else 0)
        actor = Actor(Network(checkpoint), env.rgb)
        rollout = Rollout(env, actor, argparse.Namespace(**cfg), prior_tables(PRIORS, 'cuda'))
        check_free('actor')
        while length < len(frames):
            batch, stats = rollout.collect(min(32, len(frames)-length), capture=capture)
            del batch
            if length % 160 == 0:
                check_free(f'{length/16:g}s')
            if stats['completed']:
                break
    data = np.concatenate(records)
    outcome = np.concatenate(events)
    if dm and (length != 960 or not outcome[-1, :, 1].all() or not (outcome[-1, :, 4] == 3840).all()):
        raise ValueError('incomplete DM episode')
    return frames[:length], data, np.concatenate(inputs), outcome


def main(args):
    path = checkpoint_path(args.checkpoint)
    saved = torch.load(path, weights_only=True, map_location='cpu')
    cfg, decisions = saved['args'], saved['decisions']
    del saved
    dm = cfg['arm'] in DM_ARMS and (cfg.get('fixed_dm', False) or decisions < cfg['dm_until'])
    if cfg.get('dm_curriculum') or any(cfg[k] != v for k, v in asdict(DECODER).items()):
        raise ValueError('expected a fixed environment with the team sampler')
    root = OUT/'video'/args.name
    root.mkdir(exist_ok=False, parents=True)
    frames, records, actions, events = record(args.checkpoint, cfg, dm, 60 if dm else args.seconds)
    seats = choose(records, dm)
    info = dict(checkpoint=args.checkpoint, sha256=digest(path), decisions=decisions, arm=cfg['arm'],
                seed=cfg['seed'], dm=dm, difficulty=cfg.get('level'), team_size=frames.shape[1],
                cameras=seats, frames=len(frames),
                seconds=len(frames)/16, kills=records[:, :, 3].sum(0).astype(int).tolist(),
                deaths=records[:, :, 4].sum(0).astype(int).tolist())
    print(info)
    write_capture(root, frames[:, seats], records, actions, events, info)


def write_capture(root, frames, records, actions, events, info):
    """Write three fixed POVs with their full, frame-aligned team trace."""
    np.savez(root/'trace.npz', records=records, actions=actions, events=events)
    # Lossless intermediate. Release the GPU before creating the presentation.
    checksum = hashlib.sha256()
    with av.open(str(root/'views.mkv'), 'w') as video:
        stream = video.add_stream('libx264rgb', rate=16)
        stream.width, stream.height, stream.pix_fmt = 960, 240, 'rgb24'
        stream.options = {'crf': '0', 'preset': 'veryfast', 'threads': '4'}
        for batch in frames:
            row = np.concatenate(batch, axis=1)
            checksum.update(row)
            for packet in stream.encode(av.VideoFrame.from_ndarray(row, format='rgb24')):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    info['rgb_sha256'] = checksum.hexdigest()
    (root/'capture.json').write_text(json.dumps(info, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--seconds', type=int, default=45, help='maximum duration for 5v5')
    args = parser.parse_args()
    if not args.name.isidentifier() or not 1 <= args.seconds <= 155:
        parser.error('expected a fresh run identifier and 1 to 155 seconds')
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
