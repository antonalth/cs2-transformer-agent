"""Check wire convention against convert_control and cs2_apply_look."""
import argparse
import struct
from types import SimpleNamespace
import numpy as np
import torch
from latency_eval import Delay
from policy import command_packet, lens_visible
from player_input import KEYS, translate, unpack


def test_axes():
    plan = np.zeros((1, 4, 11), dtype=np.float32)
    plan[0, :, :2] = [[3, 5], [-2, 1], [6, -7], [-8, -9]]
    plan[0, :, 2:4] = [[1, 2], [2, 1], [0, 0], [1, 1]]
    plan[0, :, 9] = [1, 0, 1, 0]
    prior = plan.copy()
    packet = command_packet(123, 42, plan)
    assert len(packet) == 192 and struct.unpack_from("<qq", packet) == (123, 42)
    wire = np.frombuffer(packet, dtype="<f4", offset=16).reshape(4, 11)
    np.testing.assert_array_equal(prior, plan)
    np.testing.assert_array_equal(wire[:, 2:], plan[0, :, 2:])
    # The server adds wire[0] to yaw and subtracts wire[1] from pitch.
    np.testing.assert_array_equal(40 + wire[:, 0], [37, 42, 34, 48])
    np.testing.assert_array_equal(10 - wire[:, 1], [5, 9, 17, 19])


def test_player():
    assert 'tab' not in [key.lower() for key in KEYS]
    stamp = 1000000000
    active = struct.pack('<qq',1000,7)
    plan = np.zeros((1,4,11), np.float32)
    plan[0,:,:4] = [1,1,1,1]
    plan[0,0,9:] = 1
    cmd = command_packet(stamp,7,plan)
    assert unpack(active,cmd,stamp+86_000_000) is None
    assert unpack(active,cmd,stamp-1) is None
    assert unpack(active,cmd[:-1],stamp) is None
    assert unpack(active,command_packet(stamp,8,plan),stamp) is None
    _,_,ticks = unpack(active,cmd,stamp)
    residual = (0.,0.)
    movement = np.zeros(2)
    for i, row in enumerate(ticks):
        dx,dy,keys,residual = translate(row,residual)
        movement += [dx,dy]
        assert keys[:4]==(True,False,True,False) and keys[-2:]==(i==0,i==0)
    assert tuple(movement)==(91,-91)
    for invalid in (np.nan, np.inf, 31):
        plan[0,-1,0] = invalid
        assert unpack(active,command_packet(stamp,7,plan),stamp) is None


def test_lens():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    assert not lens_visible(image)
    image[:, 80:240] = 128
    image[80:90, :60] = 255
    assert lens_visible(image)
    image[:, -10:] = 32
    assert not lens_visible(image)


def test_delay():
    # Track each native tick and check that a respawn only clears its own queue.
    env = SimpleNamespace(n=2, idle=torch.zeros(2, 4, 11))
    ticks = torch.arange(1, 21, dtype=torch.float32)
    for lag in (0, 2, 3, 4, 5, 16):
        delay = Delay(env, lag)
        out = []
        for i, batch in enumerate(ticks.split(4)):
            plan = batch.view(1, 4, 1).expand(2, 4, 11)
            out.append(delay(plan, torch.tensor([False, i == 2])))
        actual = torch.cat(out, dim=1)
        expected = torch.zeros_like(actual)
        expected[:, lag:] = ticks[:20-lag, None]
        expected[1, 8:8+lag] = 0
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--roam-rank", action="store_true")
    args = parser.parse_args()
    test_axes()
    test_player()
    test_lens()
    test_delay()
    if args.checkpoint:
        from policy import Policy, warmup
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            warmup(Policy(args.checkpoint, roam_rank=args.roam_rank), not args.roam_rank)
    print("Look axes, packet layout, lens detection, tick delay and respawn reset passed")
