"""Matched checkpoint trials with queued native action ticks and a sparse lobby."""
import argparse
import json
import numpy as np
import torch

from model6.rl_dm_cache import environment
from model6.rl_dm_score import TEAM_BUILD, Renderer, ASSET
from model6.team_env import activity
from policy import Policy


class Delay:
    def __init__(self, env, ticks):
        self.queue = env.idle.new_zeros(env.n, ticks, 11)
        self.ticks = ticks

    def __call__(self, action, reset):
        if not self.ticks:
            return action
        # An action sent before death must never leak to the next life.
        self.queue.masked_fill_(reset[:, None, None], 0.)
        sequence = torch.cat((self.queue, action), 1)
        self.queue = sequence[:, 4:].contiguous()
        return sequence[:, :4].contiguous()


def evaluate(env, policy, seed, delay, scale, frames, lens_gain=1., suppress_zoom=False):
    env.start(seed)
    policy.reset()
    policy.rng.manual_seed(10000 + seed)
    queue = Delay(env, delay)
    history = []
    for t in range(frames):
        env.project()
        prior = env.select(env.scan(contact=True))
        env.view()
        reset = policy.actor.reset.clone()
        action = policy.decide()
        if scale != 1. or lens_gain != 1. or suppress_zoom:
            action = action.clone()
            action[..., :2] *= scale
            if suppress_zoom:
                action[..., 10] = 0.
            if lens_gain != 1.:
                lens = visible_lens(env.rgb)
                action[..., :2] *= torch.where(lens, lens_gain, 1.)[:, None, None]
        engaged = policy.actor.confidence > policy.actor.threshold
        play = queue(action, reset)
        event = env.play(play)
        after = env.select(env.scan())
        stats = activity(prior, after, event[:, None])[:, 0]
        distance = (after[:, 0, :2]-prior[:, 0, :2]).norm(dim=-1).masked_fill(event[:, 7]==0, 0)
        history.append(torch.stack([engaged, action[...,9].any(1), distance, *stats.T], -1))
        policy.actor.reset.copy_(event[:, 7] == 0)
        env.reset_done()
    values = torch.stack(history).cpu().numpy()
    engage, fire, walk, seen, dealt, hurt, kills, deaths, ticks = np.moveaxis(values,-1,0)
    print(f"players={env.participants} seed={seed} delay={delay} gain={scale} K/D={kills.sum():.0f}/{deaths.sum():.0f} "
          f"damage={dealt.sum():.0f} seen={seen.mean():.3f} local={engage.mean():.3f} "
          f"primary={fire.mean():.3f} speed={walk.sum()*64/ticks.sum():.1f}")
    return dict(seed=seed, players=env.participants, delay=delay, gain=scale,
                kills=kills.sum(0).tolist(), deaths=deaths.sum(0).tolist(), damage=dealt.sum(0).tolist())


def visible_lens(rgb):
    return (rgb[:, 65:110, :12].amax((1,2,3)) < 3) & (rgb[:, 65:110, -12:].amax((1,2,3)) < 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="dm125_finish/55")
    parser.add_argument("--seed", type=int, nargs="+", default=[249])
    parser.add_argument("--save", help="Save per-world statistics to a new JSON file in /media")
    parser.add_argument("--lens-gain", type=float, default=1.)
    parser.add_argument("--suppress-zoom", action="store_true")
    parser.add_argument("--seats", type=int, nargs="+", default=[12, 5], choices=range(5,16),
                        help="Half the number of participants in each lobby")
    parser.add_argument("--delay", type=int, nargs="+", default=[4], choices=range(1,17))
    parser.add_argument("--gains", type=float, nargs="+", default=[1., .65])
    args = parser.parse_args()
    if args.save and not args.save.isidentifier():
        parser.error("--save expects a single identifier")
    results = []
    worlds = 25
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        with Renderer(TEAM_BUILD/"libeval.so", ASSET, "de_dust2", worlds, backend="optix") as renderer:
            for seats in args.seats:
                env = environment(renderer, worlds, ffa=True, seats=seats, solo=True, level="normal")
                policy = Policy(args.checkpoint, env.rgb)
                for seed in args.seed:
                    for delay, gain in [(0, 1.), *((d, g) for d in args.delay for g in args.gains)]:
                        results.append(evaluate(env, policy, seed, delay, gain, 16*25,
                                                args.lens_gain, args.suppress_zoom))
    if args.save:
        with open(f"/media/{args.save}.json", "x") as f:
            json.dump(dict(checkpoint=args.checkpoint, settings=vars(args), results=results), f)
