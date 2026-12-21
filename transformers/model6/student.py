"""Model6.1 vision-only experiment runner."""
import argparse
from pathlib import Path

import torch

from .student_data import prepare
from .student_train import train
from .student_eval import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'vision', 'asset'):
        parser.add_argument(key, type=Path)
    parser.add_argument('stage', choices=['prepare', 'train', 'eval', 'collect', 'latency', 'record'])
    parser.add_argument('--rank', type=int, choices=range(4), default=0)
    parser.add_argument('--variant', type=int, choices=range(4), default=0)
    parser.add_argument('--size', choices=['small', 'large'], default='small')
    parser.add_argument('--backbone', choices=['s', 'plus'], default='s',
                        help='encoder for prepare and new training runs, inferred on reload')
    parser.add_argument('--bc-only', action='store_true', help='prepare without a teacher or auxiliary targets')
    parser.add_argument('--pov', action='store_true', help='enhanced observations, isolated cache and outputs')
    parser.add_argument('--mesh', action='store_true', help='use original baked 3D players and item-aware POV')
    parser.add_argument('--character', action='store_true', help='use local imported players and carried items')
    parser.add_argument('--viewmodel', action='store_true', help='use the full animated first-person model pack')
    parser.add_argument('--character-checkpoint', action='store_true', help='evaluate a character fit with 3D foreground')
    parser.add_argument('--mesh-checkpoint', action='store_true', help='evaluate a mesh fit with imported players')
    parser.add_argument('--randomize', action='store_true',
                        help='mesh training with fixed-per-clip appearance variation, standard eval visuals')
    parser.add_argument('--base-checkpoint', action='store_true', help='evaluate a legacy checkpoint with --pov')
    parser.add_argument('--omit', choices=['foreground', 'hud', 'filter', 'compositor'],
                        help='isolate the display change during --pov evaluation')
    parser.add_argument('--minutes', action='store_true', help='prepare continuous 60s rendered clips')
    parser.add_argument('--demo-window', type=int, choices=[16,64,480,960])
    parser.add_argument('--recorded-only', action='store_true', help='prepare the full recorded training split')
    parser.add_argument('--real-window', type=int, choices=[16, 64],
                        help='train on recorded clips only, resetting history every 16 or 64 frames')
    parser.add_argument('--turn-weight', type=float, default=1.,
                        help='relative weight for active human mouse axes in a four-tick chunk')
    parser.add_argument('--name')
    parser.add_argument('--seed', type=int, default=61)
    parser.add_argument('--steps', type=int, default=1600)
    parser.add_argument('--save-at', type=int, nargs='+', default=[],
                        help='save intermediate policies at these completed update counts')
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--lr', type=float, default=.00025)
    parser.add_argument('--init')
    parser.add_argument('--dagger', type=float, default=0.)
    parser.add_argument('--lanes', type=int, default=128)
    parser.add_argument('--context-seconds', type=int, choices=[1, 4, 30, 40, 60])
    parser.add_argument('--packed', action='store_true', help='group queries without duplicating cached KV')
    parser.add_argument('--lane', type=int, default=0)
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--frames', type=int, default=480)
    parser.add_argument('--modes', type=int, choices=range(3), nargs='+', default=[0, 1])
    parser.add_argument('--skip-video', action='store_true')
    parser.add_argument('--also-eval', nargs='+', default=[],
                        help='evaluate additional checkpoints of the same architecture on identical inputs')
    parser.add_argument('--paired', action='store_true',
                        help='score matched demo renders and real POVs, including held-out cloning loss')
    parser.add_argument('--shuffle', choices=['patches', 'flow', 'both'])
    args = parser.parse_args()
    if args.save_at and (args.stage != 'train' or any(not 0 < n < args.steps for n in args.save_at)
                         or len(set(args.save_at)) != len(args.save_at)):
        parser.error('save-at requires distinct intermediate steps during training')
    args.character |= args.viewmodel
    args.mesh = args.mesh or args.character
    if args.character_checkpoint and (not args.viewmodel or args.mesh_checkpoint or args.base_checkpoint
                                      or args.stage not in ('eval', 'record')):
        parser.error('character-checkpoint requires eval or record with --viewmodel')
    if args.mesh_checkpoint and (not args.character or args.base_checkpoint or args.stage not in ('eval','record')):
        parser.error('mesh-checkpoint requires eval or record with --character')
    if args.randomize and not args.mesh:
        parser.error('randomization requires --mesh')
    args.pov = args.mesh or args.pov
    args.profile = 'character' if args.character else ('mesh' if args.mesh else 'pov')
    if args.viewmodel:
        args.profile = 'viewmodel'
    if args.demo_window and (args.real_window or args.dagger or args.stage != 'train'):
        parser.error('demo-window requires training with rendered minutes only')
    if args.minutes and (args.recorded_only or args.stage != 'prepare'):
        parser.error('minutes requires prepare without recorded-only')
    if args.real_window and (args.dagger or args.stage != 'train'):
        parser.error('real-window is for recorded-only training')
    if not 0 < args.turn_weight < float('inf'):
        parser.error('turn weight must be finite and positive')
    if args.stage != 'prepare' and not args.name:
        parser.error('specify --name for the student checkpoint')
    if args.also_eval and (args.stage != 'eval' or len(set([args.name, *args.also_eval])) != 1+len(args.also_eval)):
        parser.error('also-eval requires distinct checkpoint names and stage eval')
    if args.paired and (args.stage != 'eval' or not args.viewmodel or args.lanes < 64 or args.skip_video
                        or args.omit or args.shuffle):
        parser.error('paired requires eval --viewmodel with at least 64 lanes and no ablations')
    for token in (args.name, args.init, *args.also_eval):
        if token and Path(token).name != token:
            parser.error('use checkpoint names without directory components')
    if args.shuffle and (args.stage != 'eval' or args.lanes < 2):
        parser.error('input permutation requires evaluation with multiple lanes')
    if min(args.batches, args.batch, args.lanes, args.frames) < 1:
        parser.error('batch and frame counts must be positive')
    args.out = args.work/'student'
    args.build = args.work/'build'
    if args.base_checkpoint and (not args.pov or args.stage not in ('eval','record','latency')):
        parser.error('base-checkpoint is for evaluation or recording with --pov')
    if args.omit and (args.stage != 'eval' or not args.pov):
        parser.error('display ablations require eval --pov')
    if args.pov:
        args.out = args.out/(args.profile + ('-random' if args.randomize else ''))
        args.build = args.build/args.profile
    args.out.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        {'prepare': prepare, 'train': train, 'eval': evaluate, 'collect': evaluate,
         'latency': evaluate, 'record': evaluate}[args.stage](args)


if __name__ == '__main__':
    main()
