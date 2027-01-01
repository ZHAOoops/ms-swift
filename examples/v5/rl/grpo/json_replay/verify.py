# Copyright (c) ModelScope Contributors. All rights reserved.
"""Rescore the same rollout twice with the initial policy after training."""
import json
import math
import torch
from collections import Counter
from pathlib import Path
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from twinkle.data_format.sampling import SamplingMask
from twinkle.utils.torch_utils import replayed_selective_log_softmax


@torch.no_grad()
def verify():
    model = AutoModelForCausalLM.from_pretrained('tiny', dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    metrics_path, = Path('out').rglob('metrics.jsonl')
    step, = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert step['step'] == 1 and math.isfinite(step['loss'])
    assert math.isfinite(step['grad_norm']) and step['grad_norm'] > 0
    trained = load_file(metrics_path.parent / 'checkpoint-final' / 'model.safetensors')
    # Compare in the training dtype so that initial FP16 -> BF16 rounding cannot count as an update.
    initial = model.state_dict()
    assert trained.keys() == initial.keys()
    changes = [(after.bfloat16().float() - initial[key].cpu().float()).abs().max() for key, after in trained.items()]
    change = torch.stack(changes).max().item()
    assert math.isfinite(change) and change > 0
    print('step', step['step'], 'grad_norm', step['grad_norm'], 'max |Δweight|', change)
    rows = [json.loads(line) for line in Path('trace.jsonl').read_text().splitlines()]
    assert len(rows) == 8
    choices = Counter(row['text'] for row in rows)
    assert set(choices) == {'1', '2'}, choices
    assert step['train/n_trainable_tokens'] == sum(len(row['response_token_ids']) for row in rows)
    widths = Counter()
    replay, full = [], []
    for row in rows:
        support = SamplingMask(**row['support'])
        tokens = row['response_token_ids']
        positions = row['response_positions']
        assert len(tokens) == len(positions) == len(row['rollout_logps']) == len(support.offsets) - 1
        for token, pos, start, end in zip(tokens, positions, support.offsets, support.offsets[1:]):
            assert token == row['input_ids'][pos + 1] and token in support.token_ids[start:end]
            assert 0 < end - start <= 16
            widths[end - start] += 1
        inputs = torch.tensor([row['input_ids']], device=model.device)
        logits = model(inputs, use_cache=False).logits[:, positions]
        labels = torch.tensor([tokens], device=model.device)
        active = torch.ones_like(labels, dtype=torch.bool)
        old = torch.tensor(row['rollout_logps'], device=model.device)
        selected = replayed_selective_log_softmax(logits, labels, active, [support], 0.7)
        unrestricted = (logits.float() / 0.7).log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        replay.append(selected[0] - old)
        full.append(unrestricted[0] - old)
    print('JSON choices', choices, 'support widths', widths)
    # One binary decision and one forced EOS per byte-tokenized response.
    assert widths == {2: len(rows), 1: len(rows)}
    for name, values in [('replay', replay), ('full', full)]:
        delta = torch.cat(values)
        assert torch.isfinite(delta).all()
        print(name, 'tokens', len(delta), 'max |Δlogp|',
              delta.abs().max().item(), 'max |ratio - 1|',
              delta.expm1().abs().max().item())
    assert torch.cat(replay).expm1().abs().max() < 0.02


if __name__ == '__main__':
    verify()
