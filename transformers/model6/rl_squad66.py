"""One 6.6 variant per GPU, with the exact 6.5 training split and simulator starts."""
from .rl_squad65 import BASE, main
from .slow_report import load
from .squad66 import ARMS, Joint


def policy(arm,source):
    state = load(source)
    if source==BASE:
        net = Joint(arm,state['net'])
    else:
        if state['arm']!=arm:
            raise ValueError('wrong model')
        net = Joint(arm)
        net.load_state_dict(state['net'])
    return net.cuda()


def settings(args,arm,rank):
    if args.baseline:
        raise ValueError('use squad65 for reference runs')
    if args.controls:
        if args.stage!='play' or args.alone:
            raise ValueError('controls need a normal play run')
        args.controls = False
        args.alone = rank<2
        args.rolling = rank>=2
        return ('joint','forecast')[rank%2]
    if args.stage=='fit':
        args.anchor = True
        args.retain = 1. if arm=='lighter' else 3.
    if args.stage=='ppo' and args.alone:
        raise ValueError('disconnection is an evaluation intervention only')
    return arm


if __name__=='__main__':
    main(ARMS,policy,settings)
