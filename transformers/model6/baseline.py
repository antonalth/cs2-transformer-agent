"""Small offline CPU replay of the unmodified Model5 weights, separate interpreter."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .data import clip, recordings


@torch.inference_mode()
def run(root, work, legacy, checkpoints, vision):
    # Model5 uses flat imports. Isolate this entry point from Model6 training.
    sys.path.insert(0, str(legacy))
    from ckpt_utils import model_state_dict
    from config import GlobalConfig
    from model import CS2Model5
    from storage import nf4_encode, nf4_decode

    torch.manual_seed(6)
    cfg = GlobalConfig.from_file(checkpoints / "config.json").model
    cfg.dtype = torch.float32
    cfg.vision_model_name = str(vision)
    model = CS2Model5(cfg).eval()
    recs = []
    for side in ("CT", "T"):
        recs.append(next(r for r in recordings(work, "dev", "de_dust2")
                         if r["side"] == side and r["freeze"] and r["stop"]-r["freeze"] > 400))
    samples = [clip(root, r, (r["freeze"]-r["start"])//2 + 96, 8, 640, 480) for r in recs]
    images = torch.from_numpy(np.stack([s[0] for s in samples])).permute(0, 1, 4, 2, 3)
    audio = torch.from_numpy(np.stack([s[1] for s in samples]))
    assert all(s[2].all() for s in samples)
    x = model.encode_images(images.flatten(0, 1))
    x = nf4_decode(*nf4_encode(x), dtype=torch.float32).unflatten(0, (2, 8))
    ret = torch.ones(2, dtype=torch.long)
    result = dict(recordings=[r["video"] for r in recs], vision=vision.name, ret="win",
                  frames=16, checks=[], parameters=sum(p.numel() for p in model.parameters()))
    for step in (514000, 517195):
        path = checkpoints / f"step={step:07d}.ckpt"
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        ck = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        model.load_state_dict(model_state_dict(ck), strict=True)
        hidden = model.forward_features(x, audio, ret, None, return_hidden=True)
        session = model.init_session(2, ret)
        streamed = torch.stack([model.step(session, x[:, i], audio[:, i], return_hidden=True)
                                for i in range(8)], 1)
        logits = model.heads(hidden, torch.full((2, 8, 2), 16))
        assert all(torch.isfinite(v).all() for v in logits.values())
        diff = (hidden-streamed).abs()
        row = dict(step=step, sha256=sha, max_abs=float(diff.max()),
                   relative_l2=float(diff.norm()/hidden.norm()),
                   mouse_x_argmax=logits["mouse_x"].argmax(-1).tolist())
        print(row, flush=True)
        result["checks"].append(row)
        assert row["relative_l2"] < 1e-3
    (work / "baseline.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "legacy", "checkpoints", "vision"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
