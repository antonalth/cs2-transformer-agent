"""Single-kernel cross-power normalization for fixed CUDA motion batches."""
import torch
import triton
import triton.language as tl

from .motion import Motion


@triton.jit
def _phase(SPEC, OUT, N: tl.constexpr, FRAME: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    # The first result is reset by the caller.
    j = tl.maximum(i - FRAME, 0)
    a = tl.load(SPEC+2*i, i < N, 0.)
    b = tl.load(SPEC+2*i+1, i < N, 0.)
    c = tl.load(SPEC+2*j, i < N, 0.)
    d = tl.load(SPEC+2*j+1, i < N, 0.)
    re = a*c + b*d
    im = b*c - a*d
    norm = tl.maximum(tl.sqrt(re*re+im*im), 1.e-6)
    tl.store(OUT+2*i, re/norm, i < N)
    tl.store(OUT+2*i+1, im/norm, i < N)


def phase(spec):
    assert spec.is_contiguous() and spec.dtype == torch.complex64
    power = torch.empty_like(spec)
    n = spec.numel()
    _phase[(triton.cdiv(n, 512),)](torch.view_as_real(spec), torch.view_as_real(power),
                                   n, spec[0].numel(), 512, enable_fp_fusion=False)
    return torch.fft.irfft2(power.flatten(0, spec.ndim-3))


class FusedMotion(Motion):
    def clip(self, rgb):
        features = self.displacement(phase(self.spectrum(rgb)))
        grid = self.displacement(phase(self.grid_spectrum(rgb)))
        features = torch.cat((grid.reshape(len(rgb), -1), features), -1)
        features[0].zero_()
        return features
