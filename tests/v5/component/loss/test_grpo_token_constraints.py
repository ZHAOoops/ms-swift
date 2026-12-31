# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace

from swift.rlhf_trainers.token_constraints import TokenConstraints


def sample(ids, allowed):
    return SimpleNamespace(response_token_ids=ids, response_loss_mask=[], rollout_infos={'allowed_token_ids': allowed})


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


def test_rollout_to_trainer(tmp_path):
    from dataclasses import replace
    from tokenizers import Tokenizer, models
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    from swift.infer_engine.protocol import RolloutOutput
    from swift.rl_core.data import GRPOSample
    from swift.rlhf_trainers.arguments import GRPOConfig
    from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
    from swift.template import get_template

    class TinyModel(GPT2LMHeadModel):

        def __init__(self):
            super().__init__(GPT2Config(vocab_size=3, n_layer=1, n_head=1, n_embd=8))
            self.model_info = tokenizer.model_info
            self.model_meta = tokenizer.model_meta
            self.scores = torch.nn.Parameter(torch.tensor([[[7., 2., 1.], [3., 0., 1.], [0., 0., 0.]]]))

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.scores.clone())

    output = RolloutOutput.model_validate({
        'response': {
            'model': 'tiny',
            'choices': [{
                'index': 0,
                'message': {
                    'role': 'assistant',
                    'content': 'ok'
                },
                'finish_reason': 'stop'
            }],
            'usage': {
                'prompt_tokens': 1,
                'completion_tokens': 2,
                'total_tokens': 3
            },
        },
        'response_token_ids': [[1, 2]],
        'rollout_logprobs': [[-0.126928011, 0.0]],
        'rollout_infos': {
            'allowed_token_ids': [[1, 2], [2]]
        },
    })
    item = GRPOSample(messages=[{'role': 'user', 'content': 'prompt'}])
    item.apply_rollout_output(rollout_output=output)
    vocab = {'[UNK]': 0, 'ok': 1, '<|im_end|>': 2}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token='[UNK]')),
        eos_token='<|im_end|>',
        pad_token='[UNK]')
    tokenizer.model_info = SimpleNamespace(
        config=SimpleNamespace(),
        task_type='causal_lm',
        max_model_len=128,
        model_name='tiny',
        model_dir='',
        model_type=None,
        is_moe_model=False)
    tokenizer.model_meta = SimpleNamespace(is_multimodal=False, model_type=None)
    template = get_template(tokenizer, template_type='qwen3', loss_scale='last_round+ignore_empty_think')
    template.set_mode('train')
    args = GRPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to=[],
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        num_generations=2,
        temperature=0.5,
        beta=0.1,
        use_rollout_token_constraints=True,
        bf16=False,
        gradient_checkpointing=False,
        loss_type='grpo',
        check_model=False)
    trainer = GRPOTrainer(
        model=TinyModel(),
        ref_model=TinyModel(),
        args=args,
        template=template,
        train_dataset=[{
            'messages': item.messages
        }],
        reward_funcs=[lambda **kw: [1.]])

    for enabled in (False, True):
        trainer.args.use_rollout_token_constraints = enabled
        prepared = trainer._prepare_batch_inputs([item])[0]
        batch = prepared['grpo_batch']
        current, _ = trainer._get_per_token_logps_and_entropies(
            trainer.model, prepared['model_inputs'], batch, token_constraints=prepared.get('token_constraints'))
        logits = trainer.model.scores[:, :-1].detach() / trainer.temperature
        if enabled:
            logits[0, 0, 0] = logits[0, 1, :2] = -torch.inf
        expected = logits.log_softmax(-1).gather(-1, torch.tensor([[[1], [2]]])).squeeze(-1)
        for actual in (batch.old_per_token_logps, batch.ref_per_token_logps, current):
            torch.testing.assert_close(actual, expected)
        if enabled:
            ratio = (batch.old_per_token_logps - batch.rollout_per_token_logps).exp()
            torch.testing.assert_close(ratio, torch.ones_like(ratio))
        batch.advantages = torch.ones_like(current)
        loss = trainer.compute_loss(trainer.model, prepared)
        grad = torch.autograd.grad(loss, trainer.model.scores)[0]
        assert grad[0, 0].count_nonzero() > 0
        assert bool(grad[0, 1].count_nonzero()) != enabled

    with torch.no_grad():
        trainer.model.scores[0, 0, 1] -= 1
    updated, _ = trainer._get_per_token_logps_and_entropies(
        trainer.model, prepared['model_inputs'], batch, token_constraints=prepared.get('token_constraints'))
    torch.testing.assert_close(updated.exp(), torch.tensor([[0.5, 1.0]]))
    torch.testing.assert_close(batch.old_per_token_logps, expected)
    item.response_loss_mask = [[0, 1]]
    with pytest.raises(ValueError, match='partial response_loss_mask'):
        trainer._prepare_batch_inputs([item])
    item.response_loss_mask = []
    with pytest.raises(ValueError, match='teacher_prompt'):
        trainer._prepare_batch_inputs([replace(item, teacher_prompt='teacher')])
    item.rollout_infos.clear()
    with pytest.raises(ValueError, match='allowed_token_ids'):
        trainer._prepare_batch_inputs([item])


@pytest.mark.parametrize('option',
                         [['--rlhf_type', 'dpo'], ['--padding_free', 'true'], ['--sequence_parallel_size', '2'],
                          ['--use_liger_kernel', 'true'], ['--temperature', '0'], ['--teacher_model', 'teacher'],
                          ['--teacher_model_server', 'http://localhost']])
def test_cli_rejects_incompatible_options(option):
    from transformers import HfArgumentParser

    from swift.arguments import RLHFArguments

    parser = HfArgumentParser(RLHFArguments)
    args = ['--rlhf_type', 'grpo', '--use_rollout_token_constraints', 'true'] + option
    with pytest.raises(ValueError, match='use_rollout_token_constraints'):
        parser.parse_args_into_dataclasses(args)


def test_external_decoder_round_trip():
    import json

    from examples.v4.train.grpo.external.token_constraints import consume, produce

    payload = produce()
    data = json.loads(payload)
    assert data['rollout_infos']['allowed_token_ids'] == [{'exclude': [9, 10], 'vocab_size': 11}, [10]]
    ratio, entropy, grad = consume(payload)
    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    assert torch.isfinite(entropy).all() and entropy[0, 1] == 0
    assert grad[0, 1].count_nonzero() == grad[0, 0, 9:].count_nonzero() == 0
    assert grad[0, 0, :9].count_nonzero() == 9


@pytest.mark.parametrize('banned', [[], [0], [1, 1], [-1], [3], [True], None])
def test_invalid_exclusion(banned):
    with pytest.raises(ValueError, match='Invalid exclusion'):
        TokenConstraints.from_rollout([sample([0], [{
            'exclude': banned,
            'vocab_size': 3
        }])], torch.tensor([[0]]), torch.tensor([[True]]))


def test_dense_exclusion():
    ids = torch.tensor([[1]])
    constraints = TokenConstraints.from_rollout([sample([1], [{'exclude': [0], 'vocab_size': 3}])], ids, ids.bool())
    with pytest.raises(ValueError, match='vocab_size'):
        constraints.score(torch.zeros(1, 1, 4), ids)
    logits = torch.tensor([[[30., 1., 2.]]], requires_grad=True)
    actual, entropy = constraints.score(logits.clone(), ids, compute_entropy=True)
    policy = torch.distributions.Categorical(logits=logits[..., 1:])
    expected = policy.log_prob(ids - 1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(entropy, policy.entropy())
    torch.testing.assert_close(
        torch.autograd.grad((actual + entropy).sum(), logits)[0],
        torch.autograd.grad((expected + policy.entropy()).sum(), logits)[0])
