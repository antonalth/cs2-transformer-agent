"""Model 6 visual inference on Gamescope. Direct clients use the private seat adapter."""
import argparse
import mmap
import shutil
from pathlib import Path
import struct
import time

import numpy as np
import torch

from model6.rl_dm_score import Network, Decoder, DECODER, Steering, checkpoint_path, make_actor, make_steering

FRAME = Path("/frames/game.rgb")
TARGET = Path("/bridge/target")
DIRECT = Path("/seat").is_dir()
COMMAND = Path("/seat/command") if DIRECT else Path("/bridge/command")
MATCH = Path("/bridge/match")
SIZE = 320 * 240 * 3


def command_packet(stamp, token, actions):
    # cs2.c/src/model6/loop.cu supplies right/up. cs2_apply_look subtracts
    # right from yaw. The bot API takes world yaw (left positive) and up.
    # Keep the original policy tensor untouched for temporal conditioning.
    wire = actions.copy()
    wire[..., 0] *= -1
    return struct.pack("<qq", stamp, token) + wire.astype("<f4", copy=False).tobytes()


def lens_visible(image):
    # Native scope edges are black. The bonus HUD covers the upper left strip.
    # Reject black transitions even if the remaining HUD is still visible.
    return (image[100:148, :14].max() < 5 and image[100:148, -14:].max() < 5
            and image[74:172:4, 95:225:4].max() > 40)


class Policy:
    def __init__(self, checkpoint, rgb=None, *, roam_rank=False):
        state = torch.load(checkpoint_path(checkpoint), weights_only=True, map_location="cpu", mmap=True)["dm"]
        cfg = argparse.Namespace(**state)
        net = Network(checkpoint).requires_grad_(False)
        if rgb is None:
            rgb = torch.zeros((1, 240, 320, 3), device="cuda", dtype=torch.uint8)
        self.actor = make_actor(net, rgb, cfg.local, cfg, record=roam_rank)
        decoder = Decoder(temp=cfg.temp, sigma=cfg.sigma, hold=DECODER.hold) if cfg.sample else Decoder(temp=0., sigma=0.)
        self.steer = make_steering(self.actor, decoder, Steering(**cfg.steering), cfg.temporal_head, cfg)
        self.rng = torch.Generator(device="cuda").manual_seed(10000)
        self.host = torch.empty_like(rgb, device="cpu", pin_memory=True)
        self.view = memoryview(self.host.numpy()).cast("B")
        self.graph = None
        self.hierarchy = None
        if roam_rank:
            from model6.route_dm import BASE, Hierarchy, Router
            from model6.roam_live import DM_TRIALS, Filtered
            from model6.routes import FAMILIES
            trial = DM_TRIALS['rank']
            if checkpoint != BASE[trial.base] or len(rgb) != 1:
                raise ValueError('6.3 ranked requires its single-seat D base')
            router = Router(FAMILIES['mix']).cuda().eval().requires_grad_(False)
            self.hierarchy = Hierarchy(self.actor, self.steer, Path('/out/roam63a'),
                                       'mix', trial.period, router, trial=trial)
            self.controller = Filtered(self.hierarchy, self.steer, trial, 1630711)
            self.route_seed = 1630711
        self.reset()

    def reset(self):
        for value in self.actor.cache:
            value.zero_()
        self.actor.reset.fill_(True)
        if self.graph is None:
            self.steer.reset_match()
            if self.hierarchy is not None:
                self.hierarchy.reset(self.route_seed)
                self.route_seed += 1
                for value in self.hierarchy.cache:
                    value.zero_()
        else:
            for value, initial in self.initial:
                value.copy_(initial)

    def capture_decoder(self):
        if self.hierarchy is not None:
            raise ValueError('the multirate planner needs eager decoder control flow')
        # LocalActor already replays a graph with stable output addresses. Capture
        # the GRU and sampler separately and preserve recurrent buffers on replay.
        s = self.steer
        controls = self.actor.controls()
        self.fresh = self.actor.reset.clone()
        s.reset_match()
        s.state = s.previous.new_zeros(1, len(s.previous), s.head.memory)
        bindings = [(obj, name, getattr(obj, name))
                    for obj, names in ((s, ('previous','plan','state','age','last','wait')),
                                       (s.decoder, ('age','timer','sign'))) for name in names if hasattr(obj,name)]
        self.initial = [(v, v.clone()) for _,_,v in bindings]
        self.graph = torch.cuda.CUDAGraph()
        self.graph.register_generator_state(self.rng)
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.output = s(controls, self.rng, self.fresh, self.actor.confidence)
            for obj, name, value in bindings:
                if getattr(obj,name) is not value:
                    value.copy_(getattr(obj,name))
                    setattr(obj,name,value)
        self.reset()

    def predict(self):
        actor = self.actor
        # arena_pov.cfg disables spectator radar at source. Do not mask the
        # now-visible scene or add a synthetic gray rectangle at this location.
        actor.rgb.copy_(self.host, non_blocking=True)
        actions = self.decide().float().cpu().numpy()
        if actions.shape != (1, 4, 11) or not np.isfinite(actions).all():
            raise ValueError("Invalid policy output")
        return actions

    def decide(self):
        actor = self.actor
        if self.graph is not None:
            self.fresh.copy_(actor.reset)
            actor.controls()
            self.graph.replay()
            return self.output
        fresh = actor.reset.clone()
        controller = self.controller if self.hierarchy is not None else self.steer
        return controller(actor.controls(), self.rng, fresh, actor.confidence)


def target():
    try:
        stamp, token = struct.unpack("<qq", TARGET.read_bytes())
    except (FileNotFoundError, struct.error):
        return 0
    return token if 0 <= time.monotonic_ns() // 1_000_000 - stamp < 180 else 0


def match_signal(match):
    try:
        key, stage, clock, ticks = MATCH.read_text().split()
    except FileNotFoundError:
        return None
    return (stage, int(clock), int(ticks)) if int(key) == match else None


def request_match(loadout):
    deadline = time.monotonic() + 120
    while not target() and time.monotonic() < deadline:
        time.sleep(.1)
    if not target():
        raise RuntimeError("No active game seat")
    key = time.monotonic_ns() // 1_000_000
    tmp = MATCH.with_suffix(".request")
    tmp.write_text(f"{key} {loadout}")
    tmp.replace(MATCH.with_name("request"))
    for _ in range(300):
        state = match_signal(key)
        if state and state[0] == "start":
            print("Match started", key, state)
            return key
        time.sleep(.05)
    raise RuntimeError("No matching round start")


def read_frame(frames, output, last, control):
    # 64 Hz capture and 16 Hz inference can become phase locked. A read during
    # the writer's zero marker would cost four whole ticks if we simply skipped it.
    # Prefer the next capture when we arrive just before a frame boundary.
    start = time.monotonic_ns()
    while True:
        token = target() if control else -1
        stamp = struct.unpack_from("<Q", frames)[0]
        now = time.monotonic_ns()
        if token and stamp > last and 0 <= now - stamp < (35_000_000 if DIRECT else 100_000_000):
            if now - stamp < (4_000_000 if DIRECT else 6_000_000) or now - start >= 12_000_000:
                output[:] = memoryview(frames)[8:]
                if stamp == struct.unpack_from("<Q", frames)[0]:
                    return token, stamp
        if now - start >= 16_000_000:
            return 0, 0
        time.sleep(.0004)


@torch.no_grad()
def warmup(policy, graph):
    policy.host.zero_()
    for _ in range(8):
        policy.predict()
    if policy.hierarchy is not None:
        # Exercise two plan changes and a life reset before sending any inputs.
        def replay_routes():
            policy.route_seed = 1630711
            policy.rng.manual_seed(10000)
            output, used = [], []
            for i in range(48):
                if i in (0, 35):
                    policy.reset()
                policy.host.fill_(i*5)
                output.append(policy.predict().copy())
                used.append(bool(policy.hierarchy.used[-1].item()))
            return np.stack(output), used
        a, used = replay_routes()
        b, repeat = replay_routes()
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
        if used != repeat:
            raise RuntimeError('route ownership mismatch')
        print('Model 6.3 ranked reset and replay passed, route decisions', sum(used))
        policy.route_seed = 1630711
        policy.rng.manual_seed(10000)
    elif graph:
        # Verify the full sampled sequence with a fixed seed including a respawn.
        def replay():
            policy.rng.manual_seed(10000)
            output = []
            for i in range(24):
                if i in (0, 13):
                    policy.reset()
                policy.host.fill_(i*10)
                output.append(policy.predict().copy())
            return np.stack(output)
        expected = replay()
        policy.capture_decoder()
        np.testing.assert_allclose(replay(), expected, atol=1e-5, rtol=1e-5)
        print("CUDA graph action parity passed")
        policy.rng.manual_seed(10000)
    policy.reset()


@torch.no_grad()
def run(args):
    policy = Policy(args.checkpoint, roam_rank=args.roam_rank)
    warmup(policy, args.graph)
    print("Policy ready", args.checkpoint, "server control" if args.control else "observe only")
    last = seat = 0
    frames = None
    samples = []
    buttons = np.zeros(3, dtype=np.int64)
    scores = []
    issues, pictures, routed = [], [], []
    lens_frames = 0
    if args.snapshot:
        from PIL import Image
    match = request_match(args.loadout) if args.match or args.preview else None
    deadline = time.monotonic() + (630 if args.match else args.seconds)
    when = time.monotonic()
    while when < deadline:
        time.sleep(max(0, when - time.monotonic()))
        if match:
            signal = match_signal(match)
            if not signal:
                raise RuntimeError("Match identity lost")
            if signal[0] != "start":
                print("Match finished", match, signal)
                if abs(signal[2] - 38400) > 128:
                    raise RuntimeError("Incomplete ten-minute match")
                break
        when = max(when + 1/16, time.monotonic())
        if frames is None:
            if not FRAME.exists() or FRAME.stat().st_size != SIZE + 8:
                continue
            with FRAME.open("rb") as f:
                frames = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        token, stamp = read_frame(frames, policy.view, last, args.control)
        if not token:
            continue
        if token != seat or stamp - last > 250_000_000:
            policy.reset()
        seat, last = token, stamp
        before = time.monotonic_ns()
        actions = policy.predict()
        # Match the gain sweep after decoding so the temporal state is unchanged.
        actions[..., :2] *= args.camera_gain
        if args.lens_gain != 1. and lens_visible(policy.host[0].numpy()):
            actions[..., :2] *= args.lens_gain
            lens_frames += 1
        now = time.monotonic_ns()
        issued = args.control and now - stamp < (60_000_000 if DIRECT else 125_000_000)
        if issued:
            tmp = COMMAND.with_suffix(".tmp")
            tmp.write_bytes(command_packet(stamp, token, actions))
            tmp.replace(COMMAND)
            now = time.monotonic_ns()
        if args.trace:
            if policy.hierarchy is not None:
                routed.append(bool(policy.hierarchy.used[-1].item()))
            if len(issues) % 16 == 0:
                pictures.append(policy.host[0].numpy().copy())
            issues.append((stamp, now, issued, actions[0].copy()))
        samples.append(((now - before)/1e6, (now - stamp)/1e6, now))
        scores.append(policy.actor.confidence.item())
        buttons += [actions[..., 2:4].any(), actions[..., 9].any(), actions[..., 10].any()]
        if args.snapshot and len(samples) == 80:
            Image.fromarray(policy.host[0].numpy()).save("/bridge/observation.png")
        if args.snapshot and scores[-1] > policy.actor.threshold and scores[-1] == max(scores):
            best = policy.host[0].numpy().copy()
        if len(samples) % 160 == 0:
            report(samples[-160:])
    else:
        if args.match:
            raise RuntimeError("Timed out before match ended")
        if args.preview:
            print("Timed preview finished", match, args.seconds, "seconds")
    if not samples:
        raise RuntimeError("No fresh frames or active server camera")
    report(samples)
    active = np.asarray(scores) > policy.actor.threshold
    print(f"Visual engagement {active.mean():.3%}, threshold {policy.actor.threshold}, peak {max(scores):.2f}")
    if args.snapshot and active.any():
        Image.fromarray(best).save("/bridge/engaged.png")
    print("Decisions with movement / primary / secondary", *buttons)
    print("Camera gain, lens gain, adjusted decisions", args.camera_gain, args.lens_gain, lens_frames)
    if args.trace:
        # Write after the round so encoding never delays the following decision.
        frame_ns, sent_ns, issued, plans = zip(*issues)
        events = np.empty(0)
        if DIRECT:
            time.sleep(.15)
            events = np.fromfile("/seat/events", dtype=[("frame","<i8"),("sent","<i8"),("tick","<i4"),
                                                       ("dx","<i4"),("dy","<i4"),("keys","<i4")])
            events = events[np.isin(events["frame"], frame_ns)]
        extra = {}
        if routed:
            extra = dict(routed=routed, planner='roam63a/rank')
            print('Model 6.3 ranked route decisions', sum(routed), 'of', len(routed))
        np.savez("/bridge/trace.npz", frame_ns=frame_ns, sent_ns=sent_ns, issued=issued, plans=plans,
                 rgb=pictures, picture_index=np.arange(0,len(issues),16), confidence=scores, events=events, **extra)
        if DIRECT and match and Path('/seat/record').read_text().strip()=='1':
            shutil.copyfile('/seat/game.mjpg','/bridge/game.mjpg')


def report(samples):
    median, p95 = np.percentile(samples, (50, 95), axis=0)
    gaps = np.diff(np.asarray(samples)[:, 2]) / 1e6
    print(f"{len(samples)} decisions, inference p50/p95 {median[0]:.2f}/{p95[0]:.2f} ms, "
          f"frame publication to action {median[1]:.2f}/{p95[1]:.2f} ms, "
          f"{sum((gaps >= 125) & (gaps < 1000))} short interruptions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="dm125_finish/55")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--control", action="store_true", help="Send plans only while a private seat is active")
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=DIRECT,
                        help="Capture the recurrent action decoder as well as vision")
    parser.add_argument("--match", action="store_true", help="Restart and score a full private ten-minute game")
    parser.add_argument("--preview", action="store_true", help="Record a timed private preview, without full-game scoring")
    parser.add_argument("--roam-rank", action="store_true", help="Use Model 6.3 ranked navigation with D")
    parser.add_argument("--loadout", choices=["native", "mixed"], default="native")
    parser.add_argument("--camera-gain", type=float, default=1. if DIRECT else .65)
    parser.add_argument("--trace", action="store_true", help="Save every decoded plan and one RGB input per 16 plans")
    parser.add_argument("--lens-gain", type=float, default=1., help="Additional multiplier for visibly scoped frames")
    parser.add_argument("--snapshot", action="store_true", help="Save a single exact RGB policy input during this run")
    args = parser.parse_args()
    if args.match and not args.control:
        parser.error("--match requires --control")
    if args.preview and (args.match or not DIRECT or not args.control or not args.trace):
        parser.error("--preview requires direct private control, --trace and no --match")
    if args.roam_rank and (not DIRECT or args.graph):
        parser.error("--roam-rank requires the private player and --no-graph for the decoder")
    if not (args.match or args.preview) and args.loadout != "native":
        parser.error("--loadout requires --match or --preview")
    if not 0 < args.camera_gain <= 1 or not 0 < args.lens_gain <= 1 or args.seconds < 1:
        parser.error("Expected camera gain in (0,1] and positive duration")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
