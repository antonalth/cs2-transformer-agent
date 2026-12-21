"""Offline-only experiment on noisy visual handoffs. No live client interfaces."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from model6.fast import capture
from model6.rl_dm_cache import environment
from model6.rl_dm_score import TEAM_BUILD, Renderer, ASSET
from client_eval import trial
from policy import Policy


def install(actor,mode):
    # Capture an experimental readout on the already-loaded local RGB actor.
    # Calibration.select is the last operation before LocalActor.step's hard switch.
    calibration = actor.calibration
    original = calibration.select
    consecutive = torch.zeros_like(actor.reset)
    fresh = actor.reset.clone()
    def choose(local,base,point,score,threshold):
        local,score = original(local,base,point,score,threshold)
        above = score>threshold
        if mode=='confirm':
            use = above & consecutive & ~fresh
            consecutive.copy_(above)
        else:
            # Warm/cold thresholds, with immediate admission for strong evidence.
            keep = consecutive & ~fresh
            use = torch.where(keep, score>threshold-.15, score>threshold+.15)
            if calibration.gate is not None:
                use &= point[:,2]<=calibration.gate[1]
            consecutive.copy_(use)
        gated = torch.where(use, score.clamp_min(threshold+.001), score.clamp_max(threshold))
        return local,gated

    def step():
        fresh.copy_(actor.reset)
        return actor.step()

    if mode!='base':
        # A captured graph stores raw device addresses. These two input buffers
        # must survive the function even after we restore the eager method.
        actor.gate_buffers = (fresh,consecutive)
        calibration.select = choose
        for _ in range(3):
            step()
        actor.decide = capture(step)
        calibration.select = original


def describe(rows):
    moves,active,fresh = [torch.stack(col).cpu().numpy() for col in zip(*rows)]
    valid = ~fresh[1:]
    jump = np.linalg.norm(np.diff(moves.sum(2),axis=0),axis=-1)[valid]
    switch = np.diff(active,axis=0)[valid]
    # Non-overlapping complete half-seconds of proposed control, before transport.
    w = moves.reshape(-1,8,moves.shape[1],4,2).transpose(0,2,1,3,4)
    ok = ~fresh.reshape(-1,8,moves.shape[1])[:,1:].any(axis=1)
    w = w[ok].reshape(-1,32,2)
    net = np.linalg.norm(w.sum(1),axis=1)
    travel = np.linalg.norm(w,axis=-1).sum(1)
    small = (net>1)&(net<=4)
    return dict(transitions=len(jump),switches=int(switch.sum()), small=int(small.sum()),
                direct=int((small & (net>.9*travel)).sum()), large=int((jump>=15).sum()),
                p95_jump=float(np.percentile(jump,95)),active=float(active.mean()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['base','confirm','margin'])
    args=parser.parse_args()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        with Renderer(TEAM_BUILD/'libeval.so',ASSET,'de_dust2',24,backend='optix') as renderer:
            env=environment(renderer,24,ffa=True,seats=12,solo=True,level='normal')
            policy=Policy('dm125_finish/55',env.rgb)
            install(policy.actor,args.mode)
            def record():
                fresh=policy.actor.reset.clone()
                action=policy.decide_original()
                rows.append((action[...,:2].clone(),policy.actor.confidence>policy.actor.threshold,fresh))
                return action
            policy.decide_original=policy.decide
            policy.decide=record
            results=[]
            for seed in [81011,92117,93511,97037]:
                rows=[]
                r=trial(env,policy,seed,'both',30)
                r.update(describe(rows))
                print({k:v for k,v in r.items() if not isinstance(v,list)},flush=True)
                results.append(r)
    with Path('/media',f'gate_{args.mode}.json').open('x') as out:
        json.dump(dict(checkpoint='dm125_finish/55',results=results),out)
