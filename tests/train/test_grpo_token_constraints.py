# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace

from swift.rl_core.token_constraints import TokenConstraints


def sample(ids, allowed):
    return SimpleNamespace(response_token_ids=ids, rollout_infos={'allowed_token_ids': allowed})


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_constrained_policy(dtype):
    # The excluded logit dominates the unconstrained policy. The second token is forced.
    logits = torch.tensor([[[9., 1., 2.], [4., 2., 1.]]], dtype=dtype, requires_grad=True)
    ids = torch.tensor([[1, 2]])
    constraints = TokenConstraints.from_rollout([sample([[1, 2]], [[2, 1], [2]])], ids, ids.ne(0))
    legal = torch.tensor([[[False, True, True], [False, False, True]]])
    rollout = torch.distributions.Categorical(logits=logits.float().masked_fill(~legal, -torch.inf))
    target = rollout.log_prob(ids)
    with torch.no_grad():
        old, _ = constraints.apply(logits)
    current, entropy = constraints.apply(logits, compute_entropy=True)
    assert not torch.allclose(logits.float().log_softmax(-1).gather(-1, ids[..., None]).squeeze(-1), target)
    torch.testing.assert_close((old - target).exp(), torch.ones_like(old))
    torch.testing.assert_close((current - old).exp(), torch.ones_like(old))
    torch.testing.assert_close(entropy, rollout.entropy())
    assert current[0, 1] == entropy[0, 1] == 0
    grad = torch.autograd.grad((current + entropy).sum(), logits)[0]
    expected = torch.autograd.grad((target + rollout.entropy()).sum(), logits)[0]
    torch.testing.assert_close(grad, expected)
    assert grad[0, 1].count_nonzero() == grad[0, 0, 0] == 0
    assert grad[0, 0, 1] != 0


def test_mixed_and_unrestricted():
    ids = torch.tensor([[8, 0, 1], [9, 2, 0]])
    mask = torch.tensor([[False, True], [True, True]])
    samples = [sample([1], [None]), sample([2, 0], [None, None])]
    assert TokenConstraints.from_rollout(samples, ids, mask) is None
    samples[1] = sample([2, 0], [[2], None])
    constraints = TokenConstraints.from_rollout(samples, ids, mask)
    logits = torch.zeros(2, 2, 3, requires_grad=True)
    full = torch.distributions.Categorical(logits=logits)
    logps = full.log_prob(ids[:, -2:])
    entropy = full.entropy()
    actual, ent = constraints.apply(logits, logps, entropy, compute_entropy=True)
    keep = torch.tensor([[True, True], [False, True]])
    torch.testing.assert_close(actual, logps * keep)
    torch.testing.assert_close(ent, entropy * keep)
    actual[mask].sum().backward()
    assert logits.grad[1, 0].count_nonzero() == 0
    assert logits.grad[1, 1].count_nonzero() == 3


@pytest.mark.parametrize('allowed', [None, [], [[]], [[1, 1]], [[0]], [[-1, 1]], [[True]], [[1.0]], ['1']])
def test_invalid_sets(allowed):
    with pytest.raises(ValueError, match='allowed_token_ids'):
        TokenConstraints.from_rollout([sample([1], allowed)], torch.tensor([[1]]), torch.tensor([[True]]))


@pytest.mark.parametrize('ids,allowed', [([2, 1], [[2], [1]]), ([1], [[1]]), ([[1], [2]], [[1], [2]])])
def test_misalignment(ids, allowed):
    with pytest.raises(ValueError, match='response token|extra tokens|single rollout turn'):
        TokenConstraints.from_rollout([sample(ids, allowed)], torch.tensor([[1, 2]]), torch.tensor([[True, True]]))


def test_vocab_bound():
    constraints = TokenConstraints.from_rollout([sample([0], [[0, 3]])], torch.tensor([[0]]), torch.tensor([[True]]))
    with pytest.raises(ValueError, match='vocabulary'):
        constraints.apply(torch.zeros(1, 1, 3))


def test_rollout_to_trainer():
    from collections import defaultdict
    from contextlib import nullcontext

    from swift.infer_engine.protocol import RolloutOutput
    from swift.rl_core.data import GRPOSample
    from swift.rlhf_trainers.grpo_trainer import GRPOTrainer

    class TinyModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.tensor([[[7., 2., 1.], [3., 0., 1.], [0., 0., 0.]]]))

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.scores.clone())

    output = RolloutOutput.model_validate({
        'response': {
            'model': 'tiny',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ok'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 1, 'completion_tokens': 2, 'total_tokens': 3},
        },
        'response_token_ids': [[1, 2]],
        'rollout_logprobs': [[-0.126928011, 0.0]],
        'rollout_infos': {'allowed_token_ids': [[1, 2], [2]]},
    })
    item = GRPOSample(messages=[{'role': 'user', 'content': 'prompt'}])
    item.apply_rollout_output(rollout_output=output)
    trainer = object.__new__(GRPOTrainer)
    trainer.model = TinyModel()
    trainer.ref_model = TinyModel()
    trainer.model_kwarg_keys = {'input_ids'}
    trainer.beta = 0.1
    trainer.temperature = 0.5
    trainer.dynamic_num_samples = trainer._has_teacher = trainer.use_teacher_api = False
    trainer._is_dynamic_self_distillation = False
    trainer.args = SimpleNamespace(gradient_checkpointing_kwargs=None, report_to=[], per_device_train_batch_size=1)
    trainer.accelerator = SimpleNamespace(device=torch.device('cpu'), is_main_process=True)
    trainer._metrics = {'train': defaultdict(list)}
    trainer._template_context = lambda template: nullcontext()
    trainer.split_by_mini_batches = lambda samples: [samples]

    def encode(data, **kwargs):
        response = data['messages'][-1]['content']
        return {'input_ids': [0] + response, 'labels': [-100] + response}

    def collate(rows, **kwargs):
        return {key: torch.tensor([row[key] for row in rows]) for key in rows[0]}

    trainer.template = SimpleNamespace(padding_free=False, sequence_parallel_size=1, encode=encode,
                                       data_collator=collate, _get_response_prefix=lambda inputs: None)
    for enabled in (False, True):
        trainer.args.use_rollout_token_constraints = enabled
        prepared = trainer._prepare_batch_inputs([item])[0]
        batch = prepared['grpo_batch']
        current, _ = trainer._get_per_token_logps_and_entropies(trainer.model, prepared['model_inputs'], batch)
        logits = trainer.model.scores[:, :-1].detach() / trainer.temperature
        if enabled:
            logits[0, 0, 0] = logits[0, 1, :2] = -torch.inf
        expected = logits.log_softmax(-1).gather(-1, torch.tensor([[[1], [2]]])).squeeze(-1)
        for actual in (batch.old_per_token_logps, batch.ref_per_token_logps, current):
            torch.testing.assert_close(actual, expected)
        if enabled:
            ratio = (batch.old_per_token_logps - batch.rollout_per_token_logps).exp()
            torch.testing.assert_close(ratio, torch.ones_like(ratio))
        grad = torch.autograd.grad(current.sum(), trainer.model.scores)[0]
        assert bool(grad[0, 1].count_nonzero()) != enabled

    with torch.no_grad():
        trainer.model.scores[0, 0, 1] -= 1
    updated, _ = trainer._get_per_token_logps_and_entropies(trainer.model, prepared['model_inputs'], batch)
    torch.testing.assert_close(updated.exp(), torch.tensor([[0.5, 1.0]]))
    torch.testing.assert_close(batch.old_per_token_logps, expected)
    item.rollout_infos.clear()
    with pytest.raises(ValueError, match='allowed_token_ids'):
        trainer._prepare_batch_inputs([item])
