"""Causal dominant screen displacement from adjacent RGB observations."""
import torch


DIM = 8
GRID_DIM = DIM * 55


class Motion:
    """One clip per call, or one persistent batch of independent live streams."""
    def __init__(self, device, batch=None, grid=False):
        self.window = torch.outer(*(torch.hann_window(n, periodic=False, device=device)
                                    for n in (128, 192)))
        self.prev = None if batch is None else torch.zeros(batch, 128, 97, dtype=torch.complex64,
                                                          device=device)
        self.grid = grid
        if grid:
            hann = torch.hann_window(64, periodic=False, device=device)
            self.tile_window = torch.outer(hann, hann)
            if batch:
                self.prev_grid = torch.zeros(batch, 6, 9, 64, 33, dtype=torch.complex64, device=device)

    def grid_spectrum(self, rgb):
        gray = rgb[:, 8:232].float().mean(-1)
        crops = gray.unfold(1, 64, 32).unfold(2, 64, 32)
        return torch.fft.rfft2((crops-crops.mean((-2, -1), keepdim=True))*self.tile_window)

    def combine(self, global_features, current, previous):
        delta = self.pair(current.flatten(0, 2), previous.flatten(0, 2))
        return torch.cat((delta.reshape(len(current), -1), global_features), -1)

    def spectrum(self, rgb):
        if rgb.shape[1:] != (240, 320, 3):
            raise ValueError("motion requires 320x240 RGB")
        # Central crop reduces HUD, viewmodel and peripheral distortion.
        gray = rgb[:, 56:184, 64:256].float().mean(-1)
        return torch.fft.rfft2((gray-gray.mean((1, 2), keepdim=True))*self.window)

    @staticmethod
    def pair(current, previous):
        cross = current * previous.conj()
        return Motion.displacement(torch.fft.irfft2(cross / cross.abs().clamp_min(1e-6)))

    @staticmethod
    def displacement(corr):
        flat = corr.flatten(1)
        peak, index = flat.max(1)
        h, w = corr.shape[1:]
        y, x = index // w, index % w

        def subpixel(before, after):
            a = flat.gather(1, before[:, None])[:, 0]
            b = flat.gather(1, after[:, None])[:, 0]
            return .5 * (b-a) / (2*peak-a-b).clamp_min(1e-6)

        dx = (x+w//2) % w - w//2 + subpixel(y*w+(x-1)%w, y*w+(x+1)%w)
        dy = (y+h//2) % h - h//2 + subpixel((index-w) % (h*w), (index+w) % (h*w))
        delta = torch.stack((-dx, dy), -1)
        scale = delta.abs().log1p()
        return torch.cat((scale*delta.sign(), scale, delta.tanh(),
                          peak[:, None], torch.ones_like(peak[:, None])), -1)

    def clip(self, rgb):
        spec = self.spectrum(rgb)
        features = self.pair(spec, spec.roll(1, 0))
        if self.grid:
            grid = self.grid_spectrum(rgb)
            features = self.combine(features, grid, grid.roll(1, 0))
        features[0].zero_()
        return features

    def live(self, rgb, fresh):
        spec = self.spectrum(rgb)
        features = self.pair(spec, self.prev)
        self.prev.copy_(spec)
        if self.grid:
            grid = self.grid_spectrum(rgb)
            features = self.combine(features, grid, self.prev_grid)
            self.prev_grid.copy_(grid)
        return features.masked_fill(fresh[:, None], 0)[:, None]
