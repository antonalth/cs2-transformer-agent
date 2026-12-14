"""Causal dominant screen displacement from adjacent RGB observations."""
import torch


DIM = 8


class Motion:
    """One clip per call, or one persistent batch of independent live streams."""
    def __init__(self, device, batch=None):
        self.window = torch.outer(*(torch.hann_window(n, periodic=False, device=device)
                                    for n in (128, 192)))
        self.prev = None if batch is None else torch.zeros(batch, 128, 97, dtype=torch.complex64,
                                                          device=device)

    def spectrum(self, rgb):
        if rgb.shape[1:] != (240, 320, 3):
            raise ValueError("motion requires 320x240 RGB")
        # Central crop reduces HUD, viewmodel and peripheral distortion.
        gray = rgb[:, 56:184, 64:256].float().mean(-1)
        return torch.fft.rfft2((gray-gray.mean((1, 2), keepdim=True))*self.window)

    @staticmethod
    def pair(current, previous):
        cross = current * previous.conj()
        corr = torch.fft.irfft2(cross / cross.abs().clamp_min(1e-6))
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
        features[0].zero_()
        return features

    def live(self, rgb, fresh):
        spec = self.spectrum(rgb)
        features = self.pair(spec, self.prev)
        self.prev.copy_(spec)
        return features.masked_fill(fresh[:, None], 0)[:, None]
