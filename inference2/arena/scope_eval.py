"""Check the real deployment decoder on scoped loadouts in the pinned training simulator."""
import argparse
import torch
from latency_eval import Delay, visible_lens
from model6.rl_dm_cache import environment
from model6.rl_dm_score import TEAM_BUILD, Renderer, ASSET
from model6.team_env import activity
from policy import Policy

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="dm125_finish/55")
parser.add_argument("--seed", type=int, default=249)
parser.add_argument("--delay", type=int, default=0, choices=range(17))
parser.add_argument("--camera-gain", type=float, default=1.)
parser.add_argument("--lens-gain", type=float, default=1., help="Additional multiplier on visibly scoped frames")
parser.add_argument("--suppress-zoom", action="store_true", help="Diagnostic only, drop secondary after decoding")
parser.add_argument("--players", type=int, default=24, choices=range(10,31,2))
args = parser.parse_args()
worlds = 25
with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
    with Renderer(TEAM_BUILD/"libeval.so", ASSET, "de_dust2", worlds, backend="optix") as renderer:
        env = environment(renderer, worlds, ffa=True, seats=args.players//2, solo=True, level="normal")
        policy = Policy(args.checkpoint, env.rgb)
        for item, name in [(6,"awp"), (16,"scout"), (4,"ak")]:
            # Same loadout for everyone. This is a diagnostic, not a match ranking.
            env.gear[..., 2] = item
            env.start(args.seed)
            queue = Delay(env, args.delay)
            policy.reset()
            policy.rng.manual_seed(10000+args.seed)
            history = []
            applied = []
            for t in range(30*16):
                env.project()
                prior = env.select(env.scan(contact=True))
                rgb = env.view()
                # Both side strips are black outside the 240px lens. Exclude HUD.
                lens = visible_lens(rgb)
                reset = policy.actor.reset.clone()
                u = policy.decide().clone()
                u[..., :2] *= args.camera_gain
                if args.lens_gain != 1.:
                    u[..., :2] *= torch.where(lens, args.lens_gain, 1.)[:, None, None]
                if args.suppress_zoom:
                    u[..., 10] = 0.
                event = env.play(queue(u, reset))
                after = env.select(env.scan())
                stats = activity(prior, after, event[:, None])[:, 0]
                applied.append(torch.stack([policy.actor.confidence > policy.actor.threshold,
                                            u[..., :2].sum(1).norm(dim=1)], -1))
                history.append(torch.stack([u[..., 10].any(1), lens, u[..., 9].any(1), *stats.T], -1))
                policy.actor.reset.copy_(event[:, 7] == 0)
                env.reset_done()
            data = torch.stack(history)
            zoom, lens, fire, contact, dealt, hurt, kills, deaths, ticks = data.unbind(-1)
            confidence, camera = torch.stack(applied).unbind(-1)
            print(name, "decisions", zoom.numel(), "secondary", int(zoom.sum()), "scoped images", int(lens.sum()),
                  "primary", int(fire.sum()), "primary while scoped", int((fire*lens).sum()),
                  "kills/deaths", int(kills.sum()), int(deaths.sum()), "damage", int(dealt.sum()))
            print("  contact / active / camera deg per sec",
                  round(float(contact.float().mean()), 3), round(float(confidence.mean()), 3),
                  round(float(16*camera.mean()), 2))
