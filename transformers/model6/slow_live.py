"""Streaming 2 Hz planner, consuming only the frozen visual feature."""
import torch

from .slow import CADENCE, as_path, stream_token, tokens


class Planner:
    def __init__(self, model, prefix=None, reset=False, swap=False):
        self.model = model
        self.reset = reset
        self.swap = swap
        self.state = None
        self.history = []
        self.generated = []
        if prefix is not None:
            # A visual prefill stops immediately before the first live frame.
            if prefix.size(1)>CADENCE:
                _,self.state = model(tokens(prefix))
            self.history = list(prefix[:,-CADENCE:].float().unbind(1))

    def __call__(self,h):
        if len(self.history) in (0,CADENCE):
            feat = stream_token(h,self.history)
            out,self.state = self.model.predict(feat[:,None],None if self.reset else self.state)
            p = out[:,0]
            if self.swap:
                donor = p.roll(len(p)//2,0)
                if self.swap=='latent_only':
                    p = torch.cat((donor[:,:64],p[:,64:]),-1)
                elif self.swap=='route_only':
                    p = torch.cat((p[:,:64],donor[:,64:]),-1)
                else:
                    p = donor
            self.generated.append(p)
            self.current = as_path(p) if p.shape[-1]==14 else p
            self.history.clear()
        # The output tensor of the visual CUDA graph is reused on the next step.
        self.history.append(h.clone())
        return self.current
