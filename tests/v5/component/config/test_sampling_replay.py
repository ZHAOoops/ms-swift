# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from types import SimpleNamespace

from swift.dev.cli.rl import parse_rl_configs
from swift.dev.config import process_and_validate_configs

SCHEMA = '{"type":"integer"}'


def parse(*args):
    configs = parse_rl_configs([
        '--model', 'm', '--load_args', 'false', '--dataset', 'd', '--rlhf_type', 'grpo', '--orm', 'accuracy', '--mode',
        'ray', '--backend', 'hf', '--beta', '0', *args
    ])
    process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)
    return configs


def test_replay_cli():
    assert not parse()['rl_config'].enable_sampling_replay
    with pytest.raises(ValueError, match='enable_sampling_replay'):
        parse('--replay_json_schema', SCHEMA)
    with pytest.raises(ValueError, match='top_k'):
        parse('--enable_sampling_replay', 'true', '--replay_json_schema', SCHEMA, '--top_p', '0.95')
    configs = parse('--enable_sampling_replay', 'true', '--replay_json_schema', SCHEMA, '--top_k', '16')
    assert configs['rl_config'].replay_json_schema == SCHEMA


@pytest.mark.parametrize('name,value', [('temperature', '0'), ('temperature', 'nan'), ('replay_json_schema', '[]'),
                                        ('replay_json_schema', '{'), ('repetition_penalty', '1.2'),
                                        ('log_entropy', 'true'), ('kl_in_reward', 'true'),
                                        ('rollout_importance_sampling_mode', 'token_mask'),
                                        ('log_rollout_offpolicy_metrics', 'true'), ('rollout_sampler', 'sglang'),
                                        ('top_p', '0')])
def test_replay_refusals(name, value):
    with pytest.raises(ValueError, match=name):
        args = [] if name == 'replay_json_schema' else ['--replay_json_schema', SCHEMA]
        parse('--enable_sampling_replay', 'true', '--top_k', '4', *args, '--' + name, value)


def test_native_support_through_trajectory_and_training():
    from twinkle.data_format.sampling import SampledSequence
    from twinkle.loss import GRPOLoss
    from twinkle.model.base import TrainableModel
    from twinkle.sampler.vllm_sampler.vllm_engine import _copy_sampling_mask
    from twinkle.utils.torch_utils import replayed_selective_log_softmax
    from twinkle_agentic.rollout.ledger import TurnLedger

    # The forbidden logit dominates the full softmax. The second token is forced.
    logits = torch.tensor([[[10., 1., 2.], [10., 2., 1.]]], requires_grad=True)
    old = torch.log_softmax(logits.detach()[0, 0, 1:] / 0.5, 0)[1].item()
    support = _copy_sampling_mask(SimpleNamespace(token_ids=[[1, 2], [1]]), 2, required=True)
    ledger = TurnLedger(template=None)
    prompt = dict(input_ids=[0], messages=[dict(role='user', content='number')])
    ledger.open(prompt)
    feature = dict(
        input_ids=[0, 2, 1],
        labels=[2, 1, -100],
        completion_mask=[1, 1, 0],
        messages=prompt['messages'] + [dict(role='assistant', content='21')])
    ledger.record(
        SampledSequence('stop', [2, 1], [[(2, old)], [(1, 0.)]], new_input_feature=feature, sampling_masks=support))
    row = ledger.merge(prompt)
    from swift.dev.config import RLConfig
    from swift.dev.recipe.policy.run_policy import _forward_kwargs

    row['old_logps'] = row['rollout_logps']
    batch = _forward_kwargs(RLConfig(rl_type='grpo', enable_sampling_replay=True), [row], 0.5, micro_batch_size=1)
    _, lifted = TrainableModel._rollout_features(batch.pop('inputs'), batch, lift=True)
    labels = torch.tensor([row['response_token_ids']])
    active = torch.ones_like(labels, dtype=torch.bool)
    current = replayed_selective_log_softmax(logits, labels, active, lifted['sampling_masks'], lifted['temperature'])
    ratio = (current - torch.tensor(row['rollout_logps'])).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    loss = GRPOLoss(enable_sampling_replay=True)({
        'labels': labels
    }, {
        'logps': current
    },
                                                 old_logps=lifted['old_logps'],
                                                 advantages=[[1., 1.]])['loss']
    torch.testing.assert_close(loss, torch.tensor(-1.))
    loss.backward()
    assert logits.grad[0, 0, 2] < 0
    assert not logits.grad[0, 0, 0] and not logits.grad[0, 1].any()
    with pytest.raises(ValueError, match='sampling mask'):
        replayed_selective_log_softmax(logits, labels, active, [None], 0.5)


def test_schema_request(monkeypatch):
    import pickle
    import sys
    from dataclasses import replace
    from twinkle.data_format import SamplingParams, attach_user_data
    from twinkle.sampler.vllm_sampler.vllm_engine import _token_sampling_params

    from swift.dev.builder.streaming import build_rollout, rollout_sampling_params

    configs = parse('--enable_sampling_replay', 'true', '--replay_json_schema', SCHEMA, '--top_k', '4', '--temperature',
                    '0.8')
    params = rollout_sampling_params(32, configs['generation_config'])
    template = SimpleNamespace(truncation_strategy='delete')
    args = (object(), template, configs['rollout_config'])
    plain = build_rollout(*args, sampling_params=params)
    assert type(plain.sampling_params) is SamplingParams
    rollout = build_rollout(
        *args, sampling_params=params, replay_json_schema=configs['rl_config'].replay_json_schema, seed=7)
    request = rollout._episode_params(dict(group_key=3, sample_index=1))
    request = pickle.loads(pickle.dumps(request))
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, 'vllm.sampling_params', SimpleNamespace(StructuredOutputsParams=SimpleNamespace))
    native = _token_sampling_params(request, stop=None)
    assert native.structured_outputs.json == SCHEMA
    assert native.seed is not None and native.logprobs == 0
    assert native.temperature == 0.8 and native.top_k == 4
    for key, value in [('temperature', 0.5), ('top_k', -1), ('top_k', 32), ('top_p', 0.5), ('policy', {})]:
        row = attach_user_data({}, sampling_params={key: value})
        with pytest.raises(ValueError, match=key):
            rollout._episode_params(row).to_vllm()
    # Twinkle may adjust the remaining token budget and seed between requests.
    assert replace(request, max_tokens=3, seed=17).to_vllm().structured_outputs.json == SCHEMA
    with pytest.raises(ValueError, match='structured_outputs'):
        request.to_vllm(structured_outputs=object())
