"""Integration check for cached scene batches, native ABI and CPU streaming parity."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import torch

from .bc import replay_batches
from .policy import Policy
from .render import Replay
from .replay import SCHEMA


@torch.inference_mode()
def check(work):
    lib = ctypes.CDLL(str((work / "build/libm6render.so").resolve()))
    for symbol in ("m6_open_v2", "m6_render_v2", "m6_optix", "m6_close"):
        getattr(lib, symbol)
    rng = np.random.default_rng(42)
    counts = dict(files=0, scenes=0, rounds=0, windows=0, pov_frames=0, bytes=0)
    for path in sorted((work / "scenes").glob(f"*-v{SCHEMA}-*.npz")):
        demo = Replay(path)
        if demo.map != "de_dust2":
            continue
        batch, identity = next(replay_batches(path, work, demo.map, 4, 64, rng))
        state, audio, mask, mouse, keys = batch
        assert state.is_contiguous() and not mask.any() and state.shape == (4, 64, 108)
        assert (state[:, 1:, -2] - state[:, :-1, -2] == 4).all()
        assert (state[:, :1, -1] == state[:, :, -1]).all()
        assert all(i[0] == demo.sha for i in identity)
        assert mouse.shape == (4, 64, 2, 2) and keys.shape == (4, 64, 2, 11)
        counts["files"] += 1
        counts["rounds"] += len(np.unique(demo.round))
        counts["scenes"] += len(demo.tick)
        counts["pov_frames"] += int(demo.valid.all(-1).sum())
        counts["windows"] += len(demo.windows(64))
        counts["bytes"] += path.stat().st_size
    if not counts["files"]:
        raise ValueError("no scenes for the CPU integration check")

    torch.manual_seed(6)
    model = Policy().eval()
    cache = model.new_cache(1)
    x = torch.randn(1, 64, 300, 384)
    logits = model(x, audio[:1], mask[:1])
    out = [model(x[:, t:t+1], audio[:1, t:t+1], mask[:1, t:t+1], cache=cache) for t in range(64)]
    err = max((torch.cat([o[i] for o in out], 1)-v).abs().max().item() for i, v in enumerate(logits))
    assert err < 1e-4
    result = dict(counts=counts, state_bytes=lib.m6_state_bytes(), full_policy_max_abs=err,
                  bf16_kv_bytes=cache[0].numel()*2)
    print(json.dumps(result))
    (work / "integration.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    check(p.parse_args().work)
