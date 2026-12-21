"""One deterministic appearance per sequence, independent of targets or state."""

import torch


class RandomViews:
    def __init__(self, seed, device):
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.device = device

    def sample(self, count, frames):
        r = torch.rand(count, 9, device=self.device, generator=self.rng)
        # Exposure, warmth, foreground tint/placement, HUD opacity and visibility.
        style = torch.stack(
            (
                0.80 + 0.42 * r[:, 0],
                0.16 * (r[:, 1] - 0.5),
                0.72 + 0.56 * r[:, 2],
                0.32 * (r[:, 3] - 0.5),
                0.26 * (r[:, 4] - 0.5),
                0.32 * (r[:, 5] - 0.5),
                (0.56 + 0.44 * r[:, 6]) * (r[:, 7] > 0.20),
                (r[:, 8] > 0.28).float(),
            ),
            1,
        )
        return style.repeat_interleave(frames, 0)
