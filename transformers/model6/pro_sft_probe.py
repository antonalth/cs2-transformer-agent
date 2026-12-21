"""Hold the replay, action labels and fallback policy fixed while swapping visual estimates."""
import json
from pathlib import Path

import torch

from .pro_combat import OLD,READOUT,dm
from .pro_sft import parent,path_for
from .pro_sft_fit import install


def load(name):
    return torch.load(dm.checkpoint_path(name),weights_only=True,map_location='cpu',mmap=True)


def local(state):
    head = dm.Local(pixels=True)
    head.load_state_dict(state['head'],strict=True)
    return head.eval()


def visual(head,images,options):
    threshold = options['threshold']
    preference = None
    if options.get('focus'):
        preference = options['focus']*(head.centers-head.centers.mean(0)).norm(dim=-1)/80
    result = []
    for rgb in images.split(64):
        confidence,point = head.read(head(rgb),preference,threshold)
        # Compare actual local activation, including the distance cut.
        if options.get('gate') is not None:
            confidence = confidence.masked_fill(point[:,2]>options['gate'][1],threshold)
        result.append(torch.cat((point,(confidence-threshold)[:,None]),-1))
    return torch.cat(result)


def describe(est,point):
    dist = (est[:,:2]-point[:,:2]).norm(dim=-1)
    use = est[:,3]>0
    return dict(pct_active=100*use.float().mean(),pct_within8=100*((dist<=8)&use).float().mean(),
                median_px=dist[use].median(),p90_px=torch.quantile(dist[use],.9))


def residual(prediction,target,ticks,far):
    valid = torch.arange(4)<ticks[:,None]
    error = ((prediction[...,:2]-target[...,:2])*valid[...,None]).sum(1).norm(dim=-1)
    fire = torch.nn.functional.binary_cross_entropy_with_logits(
        prediction[...,13][valid],target[...,9][valid])
    return dict(mean=error.mean(),outside16=error[far].mean(),trigger_bce=fire)


@torch.no_grad()
def probe(root):
    net,meta = parent()
    options = load(OLD)['dm']
    detector = local(options['local'])
    print('Using previous RGB readout, threshold, focus and range',options['threshold'],
          options.get('focus'),options.get('gate'),flush=True)
    data = []
    for name in ('visual_ffa01','visual_ffa02'):
        cache = torch.load(path_for(name,0),weights_only=True,map_location='cpu',mmap=True)
        assert cache['parent']==meta['sha256']
        raw = torch.load(Path('/cache')/name/'0.pt',weights_only=True,map_location='cpu',mmap=True)
        sel = (cache['target'][...,3]>0)&(cache['ticks']>0)
        x,m7,y,a,ticks = (cache[k][sel].float() for k in ('features','detector','target','actions','ticks'))
        torch.testing.assert_close(a,raw['actions'][sel].float())
        point = detector.inputs(y[:,:2],y[:,2:3])
        old = visual(detector,raw['rgb'][sel],options)
        print(name,len(point),flush=True)
        data.append((x,m7,point,a,ticks,old))
    x,m7,point,a,ticks,old = (torch.cat(t) for t in zip(*data,strict=True))
    assert len(x)==15422
    far = (point[:,:2]-torch.tensor([160,120])).norm(dim=-1)>16
    base = net.body(x).view(-1,4,15)
    exp = dict(examples=len(x),outside16=int(far.sum()),detection={},mouse={},
               parent=residual(base,a,ticks,far))
    for k,item in [('m7',m7),('old',old)]:
        exp['detection'][k] = dict(all=describe(item,point),far=describe(item[far],point[far]))
    heads = {k:local(load(v)) for k,v in READOUT.items()}
    heads['old_raw'] = detector
    # None of the archived control networks below include any subsequent
    # temporal residual, steering, calibration or sampling. Same fallback everywhere.
    oracle = torch.cat((point,torch.ones_like(point[:,2:])),1)
    for k,det in [('oracle',oracle),('m7',m7),('old',old)]:
        results = {}
        for arm in 'CD':
            install(net,root/f'{arm}-2.pt',meta)
            head = net.combat
            value = head.mix(base,head.predict(x,det),det,det[:,3])
            results[arm] = residual(value,a,ticks,far)
        for tag,module in heads.items():
            raw = torch.cat(module.chunk(module.features(det[:,:3])),-1)
            pred = torch.where((det[:,3]>0)[:,None,None],raw,base)
            results[tag] = residual(pred,a,ticks,far)
        exp['mouse'][k] = results
    path = root/'probe.json'
    path.write_text(json.dumps(exp,default=float,allow_nan=False,indent=2)+'\n')
    print(path.read_text())
