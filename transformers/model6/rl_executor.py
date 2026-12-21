"""Model 6.2 experiment entry point. Run through rl.sh inside the pinned container."""
import argparse
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['cache','fit','evaluate','report','test',
                                          'slow_cache','slow_fit','slow_evaluate','slow_report',
                                          'plan_cache','plan_fit','plan_evaluate','plan_ppo','plan_dm','plan_report',
                                          'roam_cache','roam_fit','roam_evaluate','roam_dm','roam_report'])
    parser.add_argument('name')
    parser.add_argument('--gpu',type=int,choices=range(4),default=0)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--arm')
    parser.add_argument('--split',choices=['dev','test'],default='dev')
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error('expected a run name')
    root = Path('/out')/args.name
    if args.stage=='roam_report':
        from .roam_report import report
        return report(root,args)
    if args.stage=='plan_report':
        from .route_report import report
        return report(root,args)
    if args.stage=='slow_report':
        from .slow_report import report
        return report(root,args)
    if args.stage=='report':
        from .executor_report import report
        return report(root,args)
    if args.stage=='test':
        import unittest
        unittest.main(module='model6.test_executor',argv=['test'])
        return
    torch.set_float32_matmul_precision('high')
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.stage in ('cache','slow_cache','plan_cache','roam_cache'):
            from .executor_data import cache
            root.mkdir(exist_ok=True)
            cache(root,args.gpu,args.smoke,slow=args.stage!='cache',long_history=args.stage in ('plan_cache','roam_cache'),
                  roam=args.stage=='roam_cache')
        elif args.stage=='roam_fit':
            from .roam import train
            train(root,args)
        elif args.stage=='roam_evaluate':
            from .roam_eval import evaluate
            evaluate(root,args)
        elif args.stage=='roam_dm':
            from .route_dm import run
            run(root,args)
        elif args.stage=='plan_fit':
            from .routes import train
            train(root,args)
        elif args.stage=='plan_evaluate':
            from .route_eval import evaluate
            evaluate(root,args)
        elif args.stage in ('plan_ppo','plan_dm'):
            from .route_dm import run
            run(root,args)
        elif args.stage=='slow_fit':
            from .slow_joint import JOINT
            if args.arm in JOINT:
                from .slow_joint import train
            else:
                from .slow import train
            train(root,args)
        elif args.stage=='slow_evaluate':
            from .slow_eval import evaluate
            evaluate(root,args)
        elif args.stage=='fit':
            from .executor import train
            train(root,args)
        else:
            from .executor_eval import evaluate
            evaluate(root,args)


if __name__=='__main__':
    main()
