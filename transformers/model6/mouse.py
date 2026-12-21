"""Mouse distributions with a common 33-bin interface for sampling and replay."""
import torch


HEADS = {"flat": 33, "gated": 3 + 16, "joint": 33 * 33}
DECODERS = ("mode", "median", "direction")


def gated(raw):
    """Three direction classes, with the same conditional magnitude law for either sign."""
    direction, size = raw.float().split((3, 16), -1)
    direction = direction.log_softmax(-1)
    size = size.log_softmax(-1)
    return torch.cat((direction[..., :1] + size.flip(-1), direction[..., 1:2],
                      direction[..., 2:] + size), -1)


def quantile50(prob):
    return (prob.cumsum(-1)[..., :-1] < .5).sum(-1)


def decode(logits, rule):
    if rule == "mode":
        return logits.argmax(-1)
    p = logits.float().softmax(-1)
    if rule == "median":
        return quantile50(p)
    if rule == "direction":
        # Compare whole sign masses to the zero bin, then take the conditional median.
        left, zero, right = p.split((16, 1, 16), -1)
        signs = torch.cat((left.sum(-1, keepdim=True), zero, right.sum(-1, keepdim=True)), -1)
        sign = signs.argmax(-1) - 1
        sizes = torch.where(sign[..., None] < 0, left.flip(-1), right)
        return 16 + sign * (1 + quantile50(sizes / sizes.sum(-1, keepdim=True).clamp_min(1e-12)))
    raise ValueError(f"unknown decoder {rule}")
