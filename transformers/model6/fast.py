"""Fixed-shape GPU primitives shared by the speed tests and cloning pilot."""
import torch

from .policy import HISTORY_DIM, action_features, bc_loss, greedy
from .motion import Motion


class Vision:
    """Reuse normalization constants and keep output on the caller's CUDA stream."""
    def __init__(self, encoder):
        self.encoder = encoder
        dev = next(encoder.parameters()).device
        self.mean = torch.tensor([.485, .456, .406], device=dev)
        self.std = torch.tensor([.229, .224, .225], device=dev)

    @torch.no_grad()
    def __call__(self, rgb):
        pixels = ((rgb.float()/255 - self.mean) / self.std).permute(0, 3, 1, 2)
        return self.encoder(pixel_values=pixels).last_hidden_state[:, 5:]


def capture(fn):
    """Call on a side stream after warmup. The output buffers are reused every replay."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()

    def replay():
        graph.replay()
        return result

    return replay


def step(model, optimizer, features, audio, present, targets, history=None, mouse_zero_weight=1.,
         motion=None, plan=False, teacher_logits=None):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        if plan:
            losses = model(features, audio, present, targets, motion=motion, mask=history,
                           teacher_logits=teacher_logits)
        else:
            losses = bc_loss(model(features, audio, present, targets[0], history=history, motion=motion),
                             targets, mouse_zero_weight)
    losses.sum().backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    return torch.cat((losses.detach(), norm.view(1)))


class Stream:
    """One graph per live batch size. Caller consumes outputs before the next frame."""
    def __init__(self, model, vision, batch, sample=True, decoder=None):
        if sample and decoder is not None:
            raise ValueError("use sample=False for deterministic control")
        self.model, self.vision, self.sample = model, vision, sample
        self.decoder = decoder
        self.cache = model.new_cache(batch, torch.bfloat16)
        self.rgb = torch.zeros((batch, 240, 320, 3), device="cuda", dtype=torch.uint8)
        self.audio = torch.zeros((batch, 1, 2, 1500), device="cuda")
        self.present = torch.ones((batch, 1), device="cuda", dtype=torch.bool)
        self.reset = torch.zeros(batch, device="cuda", dtype=torch.bool)
        self.history = torch.zeros(batch, 1, HISTORY_DIM, device="cuda") if model.c.history else None
        self.motion = Motion("cuda", batch, grid=model.c.grid) if model.c.motion else None

    def feedback(self, executed):
        """Supply the actions actually applied, after any control overrides."""
        if self.history is not None:
            self.history.copy_(action_features(executed))

    @torch.inference_mode()
    def eager(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            patches = self.vision(self.rgb)[:, None]
            cue = self.motion.live(self.rgb, self.reset | (self.cache[1] == 0)) if self.motion else None
            result = self.model(patches, self.audio, self.present, cache=self.cache,
                                reset=self.reset, sample=self.sample, history=self.history, motion=cue,
                                decoder=self.decoder or "mode")
            return greedy(result, self.decoder) if self.decoder is not None else result

    @torch.inference_mode()
    def compile(self):
        for _ in range(4):
            self.eager()
        fn = capture(self.eager)
        self.cache[1].zero_()
        return fn
