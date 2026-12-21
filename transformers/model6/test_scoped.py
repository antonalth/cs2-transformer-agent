"""Camera, controls and versioned seven-map regression checks."""
import unittest

import numpy as np
import torch

from .dm_transfer import client_motion
from .scoped_replay import calibrate


class ScopeTests(unittest.TestCase):
    def test_only_calibrated_current_observation(self):
        item = np.array([6, 6, 16, 16, 6, 16, 4, 33, 35, 6, 6, 4])
        zoom = np.array([1, 2, 1, 2, 2, 2, 1, 1, 2, -1, 2, 0])
        fov = np.array([40, 10, 40, 15, 15, 10, 40, 45, 15, 40, -1, 0])
        np.testing.assert_array_equal(calibrate(item, zoom, fov),
                                      [1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1])

    def test_lens_gain(self):
        x = torch.ones(3, 4, 2)
        out, _ = client_motion(x, torch.zeros(3, 2), torch.ones(3, dtype=torch.bool),
                               torch.tensor([40., 10., 15.]))
        torch.testing.assert_close(out[1], out[0]*.25)
        torch.testing.assert_close(out[2], out[0]*.375)


def check_images(renderer, demo, status):
    from .mixed import view_status
    from .student_data import split_status
    from torch.nn.functional import grid_sample
    # Compare identical geometry at two zooms against a pinhole reprojection of
    # the first view. Ignore the reticle and the lens edge.
    yy, xx = torch.meshgrid(torch.arange(240, device='cuda')-119.5,
                            torch.arange(320, device='cuda')-159.5, indexing='ij')
    valid = (xx.square()+yy.square() < 105**2) & (xx.abs()>12) & (yy.abs()>12)
    xy = torch.stack((xx/160, yy/120), -1)
    for weapon, degrees in [(6, 10), (16, 15)]:
        rows, seats = np.where((status[...,6] == weapon) & (status[...,7] == 2) & demo.valid.all(-1))
        assert len(rows) >= 16
        pick = np.linspace(0, len(rows)-1, 16).astype(int)
        rows, seats = rows[pick], seats[pick]
        meta = torch.from_numpy(view_status(status, rows, seats)).cuda()
        _, items = split_status(meta)
        assert (items[:,10] == 2).all()
        pair = items.repeat(2, 1)
        pair[:16,10] = 1
        scenes = demo.pack(rows, seats).cuda().repeat(2,1)
        first, second = renderer(scenes, items=pair).float().movedim(-1,1).chunk(2)
        assert (first[:,:,0,0] == 0).all() and (second[:,:,0,0] == 0).all()
        def error(angle):
            ratio = float(np.tan(np.deg2rad(angle/2))/np.tan(np.deg2rad(20)))
            pred = grid_sample(first, (ratio*xy)[None].expand(16,-1,-1,-1), align_corners=False)
            return (pred-second)[:,:,valid].abs().mean().item()
        errors = {deg:round(error(deg),3) for deg in (10,15,40)}
        print('weapon',weapon,'reprojection MAE by FOV', errors,flush=True)
        assert min(errors, key=errors.get)==degrees and errors[degrees]<errors[40]*.6


def smoke():
    from .executor_data import ASSET, BUILD, Renderer
    from .seven import load_replay
    from .squad69_stream import manifest, read_clip
    from .team_env import TEAM_BUILD
    rows, _, version = manifest()
    print('training demos, decisions, team index',len(rows),sum(r['frames'] for r in rows.values()),version)
    record = next(r for r in rows.values() if r['map']=='de_dust2' and r['sha'].startswith('013956f653'))
    demo, mouse, keys, status = load_replay(record,0)
    recovered = (status[...,7] > 0) & demo.valid.all(-1)
    assert recovered.sum()==14899
    seen = 0
    for clip in record['clips']:
        _, hud, idx, _, valid, action, _ = read_clip((demo, mouse, keys, status),clip)
        zoom = hud[:,16] > 0
        mask = valid.flatten()[idx] & zoom
        seen += int(mask.sum())
        assert torch.isfinite(action[valid]).all()
    assert seen == recovered.sum()
    print('scoped decisions through training loader',seen)
    for path in (BUILD/'libm6render.so', TEAM_BUILD/'libeval.so'):
        print(path)
        with Renderer(path, ASSET, 'de_dust2', 32, backend='optix') as renderer:
            check_images(renderer,demo,status)


if __name__ == '__main__':
    smoke()
