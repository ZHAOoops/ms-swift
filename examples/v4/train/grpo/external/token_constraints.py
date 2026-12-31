# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU wire example. Pipe --produce into --consume or run without arguments for a round trip.

This decoder handles a JSON enum of single digits. IDs 0..9 are digits and 10 is EOS.
A service with a general grammar can pass its actual per-prefix legal sets to sample_step.
"""
import argparse
import sys
import torch

from swift.infer_engine.protocol import RolloutOutput
from swift.rl_core.data import GRPOSample
from swift.rlhf_trainers.token_constraints import TokenConstraints

SCHEMA = {'type': 'integer', 'enum': list(range(9))}
EOS = 10


def sample_step(logits, legal):
    """Sample from the restricted distribution and serialize the smaller side of the support."""
    vocab_size = logits.numel()
    allowed = torch.zeros(vocab_size, dtype=torch.bool)
    allowed[legal] = True
    policy = torch.distributions.Categorical(logits=logits.masked_fill(~allowed, -torch.inf))
    token = policy.sample()
    if allowed.all():
        support = None
    elif allowed.sum() > vocab_size // 2:
        support = {'exclude': (~allowed).nonzero().flatten().tolist(), 'vocab_size': vocab_size}
    else:
        support = allowed.nonzero().flatten().tolist()
    return token.item(), policy.log_prob(token).item(), support


def model_logits():
    # High illegal logits make any failure to apply the mask visible.
    return torch.arange(11, dtype=torch.float32).repeat(2, 1)


def produce():
    logits = model_logits()
    steps = [sample_step(logits[0], SCHEMA['enum']), sample_step(logits[1], [EOS])]
    ids, logps, supports = map(list, zip(*steps))
    return RolloutOutput.model_validate({
        'response': {
            'model': 'digit-enum',
            'choices': [{
                'index': 0,
                'message': {
                    'role': 'assistant',
                    'content': str(ids[0])
                },
                'finish_reason': 'stop'
            }],
            'usage': {
                'prompt_tokens': 1,
                'completion_tokens': 2,
                'total_tokens': 3
            },
        },
        'response_token_ids': [ids],
        'rollout_logprobs': [logps],
        'rollout_infos': {
            'allowed_token_ids': supports
        },
    }).model_dump_json()


def consume(payload):
    sample = GRPOSample(messages=[{'role': 'user', 'content': 'Choose a digit'}])
    sample.apply_rollout_output(rollout_output=RolloutOutput.model_validate_json(payload))
    ids = torch.tensor(sample.response_token_ids)
    constraints = TokenConstraints.from_rollout([sample], ids, torch.ones_like(ids, dtype=torch.bool))
    scores = model_logits().unsqueeze(0).requires_grad_()
    logps, entropy = constraints.score(scores.clone(), ids, compute_entropy=True)
    ratio = (logps.detach() - torch.tensor(sample.rollout_logprobs)).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    (-logps.sum()).backward()
    return ratio, entropy.detach(), scores.grad


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--produce', action='store_true')
    modes.add_argument('--consume', action='store_true')
    args = parser.parse_args()
    if args.produce:
        print(produce())
    else:
        ratio, entropy, gradient = consume(sys.stdin.read() if args.consume else produce())
        print('ratio', ratio.tolist(), 'entropy', entropy.tolist(), 'forced gradient', gradient[0, 1].norm().item())
