"""Compare the four-worker update against one pooled batch, without using GPUs."""
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn

from .team_policy import average_gradients, normalize_advantages


def main():
    dist.init_process_group('gloo', timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        assert dist.get_world_size() == 4
        torch.manual_seed(142)
        actor = nn.Sequential(nn.Linear(5, 6), nn.Tanh(), nn.Linear(6, 1))
        target = torch.randn(4, 9)
        used = torch.arange(9)[None, :] > torch.arange(4)[:, None]
        inputs = torch.randn(4, 9, 5)
        reference, count = normalize_advantages(target, used, False)
        adv, scale = normalize_advantages(target[rank], used[rank], True)
        torch.testing.assert_close(adv, reference[rank])
        torch.testing.assert_close(scale, count/4)
        expected = (actor(inputs).squeeze(-1)*reference*used).sum()/count
        expected += .05*actor(inputs[:, 0]).square().mean()
        expected.backward()
        grads = [p.grad.clone() for p in actor.parameters()]
        actor.zero_grad(set_to_none=True)
        for i in range(9):
            (actor(inputs[rank, i]).sum()*adv[i]*used[rank, i]/scale).backward()
        (.05*actor(inputs[rank, 0]).square().mean()).backward()
        average_gradients(actor)
        for param, grad in zip(actor.parameters(), grads):
            torch.testing.assert_close(param.grad, grad, rtol=2e-6, atol=2e-7)
        if rank == 0:
            print('PASS: all four workers match the pooled gradient with uneven masks and BC replay.')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
