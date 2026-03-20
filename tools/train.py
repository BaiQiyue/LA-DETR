# """by lyuwenyu
# """

# import os 
# import sys 
# sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
# import argparse

# import src.misc.dist as dist 
# from src.core import YAMLConfig 
# from src.solver import TASKS


# def main(args, ) -> None:
#     '''main
#     '''
#     dist.init_distributed()
#     if args.seed is not None:
#         dist.set_seed(args.seed)

#     assert not all([args.tuning, args.resume]), \
#         'Only support from_scrach or resume or tuning at one time'

#     cfg = YAMLConfig(
#         args.config,
#         resume=args.resume, 
#         use_amp=args.amp,
#         tuning=args.tuning
#     )

#     solver = TASKS[cfg.yaml_cfg['task']](cfg)
    
#     if args.test_only:
#         solver.val()
#     else:
#         solver.fit()


# if __name__ == '__main__':

#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config', '-c', type=str, )
#     parser.add_argument('--resume', '-r', type=str, )
#     parser.add_argument('--tuning', '-t', type=str, )
#     parser.add_argument('--test-only', action='store_true', default=False,)
#     parser.add_argument('--amp', action='store_true', default=False,)
#     parser.add_argument('--seed', type=int, help='seed',)
#     args = parser.parse_args()

#     main(args)

"""by lyuwenyu
"""

import os 
import sys 
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import argparse

import src.misc.dist as dist 
from src.core import YAMLConfig 
from src.solver import TASKS


def main(args, ) -> None:
    '''main
    '''
    dist.init_distributed()
    if args.seed is not None:
        dist.set_seed(args.seed)

    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    cfg_kwargs = {
        'resume': args.resume,
        'use_amp': args.amp,
        'tuning': args.tuning,
    }
    
    # Only override use_ema if explicitly specified via CLI
    if args.use_ema is not None:
        cfg_kwargs['use_ema'] = args.use_ema

    # allow overriding ema params from CLI
    if args.ema_decay is not None or args.ema_warmups is not None:
        ema_cfg = {'type': 'ModelEMA'}
        if args.ema_decay is not None:
            ema_cfg['decay'] = args.ema_decay
        if args.ema_warmups is not None:
            ema_cfg['warmups'] = args.ema_warmups
        cfg_kwargs['ema'] = ema_cfg

    cfg = YAMLConfig(args.config, **cfg_kwargs)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    
    if args.test_only:
        solver.val()
    else:
        solver.fit()


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, )
    parser.add_argument('--resume', '-r', type=str, )
    parser.add_argument('--tuning', '-t', type=str, )
    parser.add_argument('--test-only', action='store_true', default=False,)
    parser.add_argument('--amp', action='store_true', default=False,)
    parser.add_argument('--use-ema', action='store_true', default=None, dest='use_ema', help='Enable EMA (overrides config)')
    parser.add_argument('--no-ema', action='store_false', dest='use_ema', help='Disable EMA (overrides config)')
    parser.add_argument('--ema-decay', type=float, default=None, help='EMA decay (overrides config)')
    parser.add_argument('--ema-warmups', type=int, default=None, help='EMA warmups (overrides config)')
    parser.add_argument('--seed', type=int, help='seed',)
    args = parser.parse_args()

    main(args)






