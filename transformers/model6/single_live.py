"""One causal, visual-only simulator actor for the 6.4 experiments."""
import torch

from .decoder import Decoder, execute
from .dm_joint import RecordedDraw
from .dm_local import Local
from .dm_steering import Steering, SteeredDecoder
from .dm_transfer import ScopeHead
from .executor_data import VISION, backbone, encoder
from .fast import capture
from .motion import Motion
from .rl_single_cache import REFERENCE, decoder, sensory, settings
from .round_policy import checkpoint_path
from .single import CHANNELS, Stream
from .slow_report import load

TRAIN = Decoder(sigma=.16,temp=.7,hold='move')


class Eyes:
    """One encoder, one short-context trunk, local RGB and zoom features only."""
    @torch.no_grad()
    def __init__(self,env,*,rolling=False):
        self.rgb = env.rgb
        self.rolling = rolling
        self.reset = torch.ones(env.n,device='cuda',dtype=torch.bool)
        self.boundary = self.reset.clone()
        self.motion = Motion('cuda',env.n,grid=True)
        self.net = backbone()
        self.cache = self.net.new_cache(env.n,torch.bfloat16)
        cfg = self.cfg = settings()
        self.encoder = encoder(VISION,weights=load(checkpoint_path(REFERENCE)).get('vision'))
        args = cfg.local['args']
        self.local = Local(args['context'],args['pixels'])
        self.local.load_state_dict(cfg.local['head'])
        # Discard both pretrained action heads. Only their visual features survive.
        del self.local.chunk,self.local.embed,self.net.chunk
        self.local.cuda().eval().requires_grad_(False)
        self.pref = None
        if getattr(cfg,'focus',0.):
            centers = self.local.centers
            self.pref = cfg.focus*(centers-centers.mean(0)).norm(dim=-1)/80
        self.scope = ScopeHead(cfg.temporal_head['scope_temp'])
        self.scope.load_state_dict({k[6:]:v for k,v in cfg.temporal_head['weights'].items()
                                    if k.startswith('scope.')})
        self.scope.cuda().eval().requires_grad_(False)
        for _ in range(4):
            self.step()
        self.observe = capture(self.step)

    def step(self):
        flow = self.motion.live(self.rgb,self.boundary)
        p = self.encoder(self.rgb).bfloat16()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = self.net.observe(p[:,None],None,None,cache=self.cache,reset=self.boundary,motion=flow)
        x,score = self.local_features(p)
        return h[:,0].bfloat16(),x,score

    def local_features(self,p):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output = self.local(self.rgb if self.local.pixels else p)
        score,point = self.local.read(output,self.pref,self.cfg.threshold)
        if self.cfg.gate is not None:
            # Mirror D's censored depth measurement in the stored teacher examples.
            score = score.masked_fill(point[:,2]>self.cfg.gate[1],self.cfg.threshold)
        x = sensory(point,score,self.cfg.threshold,self.scope(p))
        return x,score

    def begin(self):
        self.t = 0
        self.reset.fill_(True)
        for v in self.cache:
            v.zero_()

    def controls(self):
        self.boundary.copy_(self.reset if self.rolling else self.reset | (self.t%16==0))
        h,local,self.confidence = self.observe()
        self.t += 1
        self.reset.zero_()
        return h.clone(),local.clone()


class SharedNoise:
    """Keep the random offsets for 250 ms, never the chosen movement.

    Draw and discard unused noise so all other RNG streams remain matched.
    Evaluation only. Correlated samples do not obey independent PPO likelihoods.
    """
    def __init__(self,decoder):
        self.decoder,self.previous = decoder,None

    def reuse(self,noise):
        if self.previous is None:
            self.age = torch.zeros_like(self.fresh,dtype=torch.long)
            self.previous = noise
        refresh = self.fresh | (self.age>=4)
        self.age = torch.where(refresh,1,self.age+1)
        self.previous = [torch.where(refresh[:,None,None],x,y) for x,y in zip(noise,self.previous)]
        return self.previous

    def __call__(self,params,generator):
        return execute(self.decoder.draw(params,generator,movement_noise=self.reuse))


class Controller:
    def __init__(self,actor,model,mode='own',train=False,prefix=None,sampling='independent'):
        if sampling not in ('independent','shared','damped','both') or (train and sampling!='independent'):
            raise ValueError('only independent samples are supported for PPO')
        actor.begin()
        self.policy = Stream(model,mode,prefix)
        self.prefill = prefix is not None
        cfg = actor.cfg
        self.rows = []
        self.train = train
        self.draw = (SharedNoise(decoder(cfg)) if sampling in ('shared','both')
                     else RecordedDraw(TRAIN if train else decoder(cfg)))
        # Only the fixed velocity filter survives. No key edits, mixed cameras,
        # confidence-triggered actions, controller selection or button overrides.
        s = cfg.steering
        damping = s['glide'] if sampling in ('damped','both') else s['damping']
        filt = Steering(smooth=s['smooth'],gentle=s['gentle'],damping=damping)
        self.decode = SteeredDecoder(filt,self.draw,actor.rgb,cfg.threshold)

    def __call__(self,features,generator,fresh,confidence):
        h,x = features
        if self.prefill:
            fresh = torch.zeros_like(fresh)
            self.prefill = False
        p,v = self.policy(h,x,fresh)
        if isinstance(self.draw,SharedNoise):
            self.draw.fresh = fresh
        u = self.decode(p.split(CHANNELS,-1),generator,fresh,confidence)
        if self.train:
            self.rows.append((h,x,fresh,p,v,self.draw.sample))
        return u
